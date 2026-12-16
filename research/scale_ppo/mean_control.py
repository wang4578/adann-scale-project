import argparse
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from scale_ppo import base, init


@torch.inference_mode()
def run(folder, seed, pool):
    state = torch.load(base.WEIGHTS, weights_only=True, map_location='cpu')['model']
    net = init(state, True, seed)
    path = folder / 'joint' / 'policy.pt'
    assert base.digest(path) == json.loads((folder / 'joint/train.json').read_text())['sha']
    params = torch.load(path, weights_only=True, map_location='cpu')
    assert set(params) == {k for k in net.state_dict() if base.policy(k) or k.startswith('scale_head.')}
    net.load_state_dict({**state, **params}, strict=True)
    train, hold, val = base.data()
    scales = []
    with torch.autocast('cuda'):
        for x, _ in base.batches(base.V2, train, 128, pool):
            result = net(x, seq_l=4)
            scales.append(torch.stack(result['actions'],1)[...,2])
    mean = torch.cat(scales).double().mean(0).float()
    print('train mean', seed, (64+96*mean).tolist(), flush=True)

    def override(layer, inputs, output):
        return torch.logit(mean[len(net.means)]).expand_as(output)

    hook = net.scale_head.register_forward_hook(override)
    for split, root, rows in [('v2', base.V2, hold), ('imagenet', base.VAL, val)]:
        preds, labels = [], []
        for b, (x, y) in enumerate(base.batches(root, rows, 128, pool)):
            with torch.autocast('cuda'):
                result = net(x, seq_l=4)
            sides = torch.stack(result['actions'],1)[...,2]
            torch.testing.assert_close(sides, mean.expand_as(sides))
            preds.append(result['x_focus'][-1].float().argmax(1).short())
            labels.append(y)
            if b % 100 == 0:
                print(split, 128*b+len(x), flush=True)
        ids = [r['sha256' if split == 'v2' else 'validation_id'] for r in rows]
        pred, label = torch.cat(preds).cpu().numpy(), torch.cat(labels).cpu().numpy()
        np.savez_compressed(folder / (split + '-mean.npz'), pred=pred, ids=ids, labels=label,
                            train_mean=(64+96*mean).cpu().numpy())
        print(split, seed, (pred==label).mean(), flush=True)
    hook.remove()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('seed', type=int, choices=base.SEEDS)
    args = parser.parse_args()
    torch.set_num_threads(1)
    with ThreadPoolExecutor(4) as pool:
        run(Path('full') / str(args.seed), args.seed, pool)
