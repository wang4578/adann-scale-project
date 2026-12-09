import torch

from evaluate_adaptive_readouts import fuse
from models.dynamic_deitS import dynamic_deitS


OFFSETS = ((0.0, 0.0), (-0.20, 0.0), (0.20, 0.0), (0.0, -0.20), (0.0, 0.20))
STATE_PROJECTION = 24


def pool_regions(state, area):
    weights = area / area.sum(-1, keepdim=True).clamp_min(1e-7)
    return weights @ state


def cell_areas(lo, hi, cells):
    cuts = torch.arange(cells + 1, device=lo.device, dtype=lo.dtype) / cells
    clipped = (torch.minimum(hi[..., None], cuts[1:]) - torch.maximum(lo[..., None], cuts[:-1])).clamp_min(0)
    return (clipped[..., 0, :, None] * clipped[..., 1, None, :]).flatten(-2)


def candidate_features(state, action, previous, side, image_size, projection):
    action, previous = action.float(), previous.float()
    offsets = action.new_tensor(OFFSETS)
    proposed = (action[:, None, :] + offsets).clamp(0, 1)
    diff = proposed - action[:, None, :]
    feasible = diff.abs().amax(-1) > 0.025
    feasible[:, 0] = True
    width = side / image_size
    start = proposed * (1 - width)
    previous_start = previous[:, None, :] * (1 - width)
    end = start + width
    prior_end = previous_start + width
    cells = state.shape[-1]
    area = cell_areas(start, end, cells)
    overlap = cell_areas(torch.maximum(start, previous_start), torch.minimum(end, prior_end), cells)
    tokens = state.float().flatten(2).transpose(1, 2) @ projection
    basic = torch.cat((proposed, diff, diff.abs().sum(-1, keepdim=True), pool_regions(tokens, area)), -1)
    coverage = torch.cat((overlap.sum(-1, keepdim=True) / (width ** 2), proposed - previous[:, None, :],
                          pool_regions(tokens, (area - overlap).clamp_min(0)), pool_regions(tokens, overlap)), -1)
    return proposed, basic, coverage, feasible


def pick_action(basic, coverage, feasible, selector):
    features = torch.cat((basic, coverage), -1) if selector["coverage"] else basic
    difference = features - features[:, :1]
    weighted = difference / features.new_tensor(selector["scale"])
    scores = (weighted * features.new_tensor(selector["coeffs"])).sum(-1).masked_fill(~feasible, -torch.inf)
    best, choice = scores.max(1)
    return torch.where(best >= selector["threshold"], choice, 0)


def classification_readouts(result, fusion):
    heads = [*result["x_glance"], *result["x_focus"], result["outputs_reg_focus_net"]]
    return result["x_focus"][-1], fuse(torch.stack(heads, dim=1), fusion)


class CoverageDeiTS(dynamic_deitS):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        generator = torch.Generator(device="cpu").manual_seed(1138)
        matrix = torch.randn(self.feature_in_chans, STATE_PROJECTION, generator=generator)
        self.register_buffer("coverage_projection", torch.linalg.qr(matrix).Q, persistent=False)
        self.coverage_mode = None
        self.policy_net_patch.register_forward_pre_hook(self.capture_state)

    def capture_state(self, module, args):
        state, step = args
        if self.coverage_mode is not None and step == 1:
            self.coverage_state = state

    def forward_backbone(self, imgs, seq_l=4, ppo_std_this_iter=None):
        self.coverage_step = 0
        self.coverage_trace = None
        self.coverage_state = None
        return super().forward_backbone(imgs, seq_l=seq_l, ppo_std_this_iter=ppo_std_this_iter)

    def get_img_patches(self, images, actions, patch_size, image_size):
        step = self.coverage_step
        self.coverage_step += 1
        if self.coverage_mode is not None and step == 0:
            self.previous_action = actions[:, :2]
        if self.coverage_mode is not None and step == 1:
            with torch.autocast(device_type=images.device.type, enabled=False):
                proposed, basic, coverage, feasible = candidate_features(
                    self.coverage_state, actions[:, :2], self.previous_action, patch_size, image_size,
                    self.coverage_projection)
                if isinstance(self.coverage_mode, int):
                    choice = torch.where(feasible[:, self.coverage_mode], self.coverage_mode, 0)
                else:
                    choice = pick_action(basic, coverage, feasible, self.coverage_mode)
                batch_ids = torch.arange(len(actions), device=images.device)
                selected = proposed[batch_ids, choice]
                used = actions.clone()
                used[:, :2] = selected.to(used.dtype)
                self.coverage_trace = {"basic": basic, "coverage": coverage, "feasible": feasible, "choice": choice,
                                       "previous": self.previous_action.float(), "proposal": actions[:, :2].float(),
                                       "actual": used[:, :2].float()}
                actions = used
        return super().get_img_patches(images, actions, patch_size, image_size)
