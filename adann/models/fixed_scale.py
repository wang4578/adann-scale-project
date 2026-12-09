import torch

from .dynamic_deitS import dynamic_deitS
from .rgb_scale import RGBScaleDeiTS, candidate_geometry, reference_theta, sample_geometry


class FixedWindowDeiTS(RGBScaleDeiTS):
    def __init__(self, *args, window_side=112, border_policy="pad", **kwargs):
        if window_side not in (80, 112, 160):
            raise ValueError("window_side must be 80, 112 or 160")
        if border_policy not in ("pad", "fallback"):
            raise ValueError("border_policy must be pad or fallback")
        super().__init__(*args, scale_mode="fixed", **kwargs)
        self.window_side = window_side
        self.border_policy = border_policy

    def get_img_patches(self, input_frames, actions, patch_size, image_size):
        reference = reference_theta(actions, patch_size, image_size)
        candidates = reference.new_tensor(self.scale_config.sides).unsqueeze(0)
        centers, feasible = candidate_geometry(reference, candidates, image_size)
        candidate_index = self.scale_config.sides.index(self.window_side)
        requested_fits = feasible[:, candidate_index]
        side = reference.new_full((actions.shape[0],), self.window_side)
        if self.border_policy == "fallback":
            side = torch.where(requested_fits, side, side.new_full(side.shape, 112))
        theta = reference.clone()
        theta[:, 0, 0] = torch.where(side == 112, reference[:, 0, 0], side / image_size)
        theta[:, 1, 1] = torch.where(side == 112, reference[:, 1, 1], side / image_size)
        half = side / 2
        low = (centers - half[:, None]).clamp(0, image_size)
        high = (centers + half[:, None]).clamp(0, image_size)
        visible = (high - low).clamp_min(0).prod(1)
        padding_fraction = (1 - visible / side.square()).clamp(0, 1)
        self.crop_trace.append({
            "side": side.detach(),
            "requested_side": side.new_full(side.shape, self.window_side),
            "center_xy": centers.detach(),
            "feasible": feasible.detach(),
            "requested_fits": requested_fits.detach(),
            "padding_fraction": padding_fraction.detach(),
            "theta": theta.detach(),
        })
        if self.window_side == 112:
            return dynamic_deitS.get_img_patches(self, input_frames, actions, patch_size, image_size)
        return sample_geometry(input_frames, theta, patch_size, self.glance_feature_size)
