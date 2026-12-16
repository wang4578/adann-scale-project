from pathlib import Path
import sys
import torch

local = Path(__file__).resolve().parents[2] / 'adann'
sys.path.extend([str(local / 'models'), str(local)])
from scale_ppo import ScalePolicy, geometry, base

torch.manual_seed(73)
torch.set_num_threads(2)
device = 'cuda' if torch.cuda.is_available() else 'cpu'
x = torch.randn(4, 3, 288, 288, device=device)
y = torch.arange(4, device=device)
model = ScalePolicy(True, 73).eval().to(device).requires_grad_(False)
ref = base.dynamic_deitS(**base.CONFIG).eval().to(device).requires_grad_(False)
ref.load_state_dict({k: v for k, v in model.state_dict().items() if not k.startswith('scale_head.')})

for dtype in [torch.float32, torch.float16]:
    a = torch.rand(4, 4, device=device, dtype=dtype)
    old = ref.get_img_patches(x, a, 112, 288)
    new = geometry(x, a[:, :2], x.new_full((4, 1), 112))
    for t, u in zip(old, new):
        torch.testing.assert_close(t, u, rtol=0, atol=0)
yx = x.new_tensor([[0,0],[1,1],[.25,.75],[.5,.5]])
size = x.new_tensor([64,160,96,144])
crop, reuse, write = geometry(x, yx, size)
torch.testing.assert_close(write, ((reuse + 1) * 3).permute(0,3,1,2))
torch.testing.assert_close(reuse.mean((1,2)), (2*yx.flip(1)-1)*(1-size[:,None]/288))
torch.testing.assert_close((reuse[:,0,-1,0]-reuse[:,0,0,0])*288*7/12, size)
assert crop.shape == (4,3,112,112)
print('geometry passed', flush=True)
with torch.no_grad(), torch.autocast(device, enabled=device=='cuda'):
    a, b = ref(x), model(x)
    for i in range(4):
        assert torch.equal(a['actions'][i], b['actions'][i][:, :2])
        assert torch.equal(a['x_focus'][i], b['x_focus'][i])
        assert (b['actions'][i][:, 2] == .5).all()
print('four-step identity passed', flush=True)
for k, p in model.named_parameters():
    p.requires_grad_(base.policy(k) or k.startswith('scale_head.'))
rec = base.rollout(model, x, y, .25)
order = torch.tensor([2,0,3,1], device=device)
scores, v, _ = model.evaluate_policy_net(4, rec['states'].unbind(1), rec['actions'].unbind(1), order, .25)
torch.testing.assert_close(scores, rec['oldlog'][order], atol=2e-4, rtol=2e-4)
adv, returns = base.gae(rec['rewards'], rec['v'])
loss = -((scores - rec['oldlog'][order]).exp() * adv[order]).mean() + (v - returns[order]).square().mean()
loss.backward()
for p in (model.scale_head.weight, model.policy_net_patch.output_head[0].weight, model.policy_net_patch_stateV.output_head[0].weight):
    assert p.grad.isfinite().all() and p.grad.norm().item() > 0
torch.optim.AdamW(model.scale_head.parameters(), lr=.0003).step()
with torch.no_grad(), torch.autocast(device, enabled=device=='cuda'):
    scaled = model(x)
    model.force112 = True
    restored = model(x)
    assert (torch.stack(scaled['actions'])[..., 2] != .5).any()
    assert all(torch.equal(r, s) for r, s in zip(restored['x_focus'], a['x_focus']))
print('joint score, gradients and forced-size ablation passed', device)
