from pathlib import Path
import argparse
import json
import math
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / sub) for sub in ('ppo', 'ppo_boundary')]
import continue_ppo as base
import logprob


def geometry(frames, yx, side, patch=112, grid_size=7):
    n, _, h, w = frames.shape
    assert h == w
    side = side.reshape(n, 1).to(yx)
    low = yx * (w - side)
    high = low + side
    theta = torch.zeros((n, 2, 3), device=frames.device)
    theta[:, 0, 0] = theta[:, 1, 1] = side[:, 0] / w
    theta[:, :, 2] = (-1 + (low + high) / w).flip(1)
    pixels = F.affine_grid(theta, (n, 1, patch, patch), align_corners=False)
    crop = F.grid_sample(frames, pixels, mode='bicubic', align_corners=False)
    reuse = F.affine_grid(theta, (n, 1, grid_size, grid_size), align_corners=False)
    write = ((reuse + 1) / 2 * (grid_size - 1)).permute(0, 3, 1, 2)
    return crop, reuse, write


class ScalePolicy(base.dynamic_deitS):
    def __init__(self, joint, seed):
        super().__init__(**base.CONFIG)
        self.joint = joint
        self.force112 = False
        self.seed = seed
        self.noise = None
        self.scale_head = nn.Linear(512, 1)
        nn.init.zeros_(self.scale_head.weight)
        nn.init.zeros_(self.scale_head.bias)
        self.policy_net_patch.output_head.register_forward_hook(self.capture)

    def capture(self, layer, inputs, output):
        mu = output.float()
        if self.joint:
            with torch.autocast(mu.device.type, enabled=False):
                scale = self.scale_head(inputs[0].float()).sigmoid()
            mu = torch.cat([mu, scale], -1)
        self.means.append(mu)

    def forward_backbone(self, imgs, seq_l=4, ppo_std_this_iter=None):
        self.means, self.draws, self.std = [], [], ppo_std_this_iter
        result = super().forward_backbone(imgs, seq_l, ppo_std_this_iter)
        assert len(self.means) == len(self.draws) == seq_l
        result['actions'] = self.draws
        if self.training:
            result['actions_logprobs'] = [
                logprob.clipped_normal_logprob(a, m, self.std)[:, None]
                for a, m in zip(self.draws, self.means)]
        return result

    def get_img_patches(self, input_frames, actions, patch_size, image_size):
        yx = actions[:, :2]
        if not self.joint:
            self.draws.append(yx)
            return super().get_img_patches(input_frames, actions, patch_size, image_size)
        scale = self.means[-1][:, 2:]
        if self.training:
            if self.noise is None:
                self.noise = torch.Generator(device=yx.device).manual_seed(self.seed + 5000)
            eps = torch.randn(scale.shape, device=yx.device, generator=self.noise)
            scale = (scale + self.std * eps).clamp(0, 1)
        if self.force112:
            assert not self.training
            scale = torch.full_like(scale, .5)
        self.draws.append(torch.cat([yx.float(), scale], -1))
        return geometry(input_frames, yx, 64 + 96 * scale, patch_size, self.focus_feature_size)

    def evaluate_policy_net(self, seq_l, old_states, old_actions, batch_index, ppo_std_this_iter):
        self.means = []
        _, values, entropy = super().evaluate_policy_net(
            seq_l, old_states, [a[:, :2] for a in old_actions], batch_index, ppo_std_this_iter)
        means = torch.stack(self.means, 1)
        actions = torch.stack(old_actions, 1)[batch_index]
        assert actions.shape == means.shape
        scores = logprob.clipped_normal_logprob(actions, means, ppo_std_this_iter)
        return scores, values, entropy * (means.shape[-1] / 2)


def init(state, joint, seed):
    model = ScalePolicy(joint, seed)
    missing, extra = model.load_state_dict(state, strict=False)
    assert not extra and set(missing) == {'scale_head.weight', 'scale_head.bias'}
    return model.eval().requires_grad_(False).cuda()


def train(state, joint, seed, rows, pool, out, smoke):
    model = init(state, joint, seed)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    params = {k: p.requires_grad_(True) for k, p in model.named_parameters()
              if base.policy(k) or (joint and k.startswith('scale_head.'))}
    groups = []
    for new, lr in [(False, 1e-5), (True, 3e-4)]:
        for decay in [True, False]:
            ps = [p for k, p in params.items() if k.startswith('scale_head.') == new
                  and (p.ndim > 1) == decay]
            if ps:
                groups.append(dict(params=ps, lr=lr, weight_decay=.05 if decay else 0.))
    opt = torch.optim.AdamW(groups)
    history, records = [], []
    start = time.time()
    for epoch in range(1 if smoke else 2):
        order = rng.permutation(len(rows))[:800 if smoke else 8000]
        for x, y in base.batches(base.V2, [rows[i] for i in order], 80, pool):
            std = .10 + .075 * (1 + math.cos(math.pi * len(history) / 19))
            records.append(base.rollout(model, x, y, std))
            if len(records) < 10:
                continue
            stats = base.update(model, opt, records, std)
            if joint:
                side = 64 + 96 * torch.cat([r['actions'] for r in records])[..., 2]
                stats['sample_mean_px'] = side.mean(0).tolist()
                stats['scale_grad'] = model.scale_head.weight.grad.norm().item()
                stats['weight_norm'] = model.scale_head.weight.detach().norm().item()
            history.append(stats)
            records.clear()
            print(out.name, epoch + 1, len(history), stats['steps'][0]['kl'],
                  stats['steps'][-1]['clip'], stats.get('weight_norm'), flush=True)
    assert len(history) == (1 if smoke else 20) and not records
    assert all(torch.equal(v.cpu(), state[k]) for k, v in model.state_dict().items()
               if k in state and k not in params)
    assert not torch.equal(params['policy_net_patch.output_head.0.weight'].cpu(),
                           state['policy_net_patch.output_head.0.weight'])
    if joint:
        assert history[-1]['weight_norm'] > 0 and history[0]['scale_grad'] > 0
    torch.save({k: v.detach().cpu() for k, v in params.items()}, out / 'policy.pt')
    stats = dict(history=history, frozen_verified=True, seconds=time.time() - start,
                 sha=base.digest(out / 'policy.pt'))
    (out / 'train.json').write_text(json.dumps(stats, indent=2, allow_nan=False))
    return model


@torch.inference_mode()
def evaluate(original, fixed, joint, rows, root, split, pool, path):
    parts = []
    for b, (x, y) in enumerate(base.batches(root, rows, 128, pool)):
        preds, ce, actions, sizes = [], [], [], []
        for net, disable in [(original, False), (fixed, False), (joint, False), (joint, True)]:
            net.force112 = disable
            with torch.autocast('cuda'):
                d = net(x, seq_l=4)
            logits = torch.stack(d['x_glance'] + d['x_focus'], 1).float()
            preds.append(logits.topk(5, dim=2).indices.short())
            ce.append(-logits.log_softmax(2).gather(2, y[:, None, None].expand(-1,5,1)).squeeze(2))
            pos = torch.stack(d['actions'], 1).float()
            actions.append(pos[..., :2])
            sizes.append(64 + 96 * pos[..., 2] if pos.shape[-1] == 3 else torch.full_like(pos[..., 0], 112))
        joint.force112 = False
        ids = [r['sha256' if split == 'v2' else 'validation_id'] for r in rows[128*b:128*(b+1)]]
        rec = dict(ids=np.array(ids), labels=y.cpu().numpy())
        for key, fields in [('top5', preds), ('ce', ce), ('yx', actions), ('side', sizes)]:
            rec[key] = torch.stack(fields, dim=1).cpu().numpy()
        assert (rec['ce'][:, :1, 0] == rec['ce'][:, :, 0]).all()
        assert np.isfinite(rec['ce']).all()
        parts.append(rec)
        if b % 50 == 0:
            print(split, b*128+len(y), len(rows), flush=True)
    data = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    with path.with_suffix('.tmp').open('wb') as f:
        np.savez_compressed(f, **data)
    path.with_suffix('.tmp').replace(path)
    print(split, 'Top1', (data['top5'][:, :, -1, 0] == data['labels'][:, None]).mean(0),
          'mean sides', data['side'][:, 2].mean(0), 'sd', data['side'][:, 2].std(0), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--seed', type=int, choices=base.SEEDS, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--smoke', action='store_true')
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    cfg = dict(base.metadata(), experiment=base.digest(Path(__file__)),
               scores=base.digest(Path(logprob.__file__)), seed=args.seed, smoke=args.smoke,
               scale_lr=.0003, side=[64, 160], order=['original', 'fixed', 'joint', 'forced112'])
    out = args.out / str(args.seed)
    out.mkdir(exist_ok=True, parents=True)
    lock = out / 'config.json'
    if lock.exists():
        assert json.loads(lock.read_text()) == cfg
    else:
        lock.write_text(json.dumps(cfg, indent=2))
    state = torch.load(base.WEIGHTS, weights_only=True, map_location='cpu')['model']
    rows, hold, val = base.data()
    original = base.init(state)
    nets = []
    with ThreadPoolExecutor(4) as pool:
        for joint in [False, True]:
            folder = out / ('joint' if joint else 'fixed')
            folder.mkdir(exist_ok=True)
            if (folder / 'train.json').exists():
                assert json.loads((folder / 'train.json').read_text())['sha'] == base.digest(folder / 'policy.pt')
                net = init(state, joint, args.seed)
                net.load_state_dict(torch.load(folder / 'policy.pt', weights_only=True, map_location='cpu'), strict=False)
            else:
                net = train(state, joint, args.seed, rows, pool, folder, args.smoke)
            nets.append(net)
        for split, root, subset in [('v2', base.V2, hold), ('imagenet', base.VAL, val)]:
            result = out / (split + '.npz')
            if not result.exists():
                evaluate(original, *nets, subset[:128] if args.smoke else subset, root, split, pool, result)
    print('COMPLETE', args.seed, flush=True)


if __name__ == '__main__':
    main()
