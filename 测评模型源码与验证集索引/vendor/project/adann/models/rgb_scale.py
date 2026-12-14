from dataclasses import dataclass
import math

import torch
import torch.nn.functional as F

from .dynamic_deitS import dynamic_deitS


@dataclass(frozen=True)
class ScaleConfig:
    sides: tuple = (112, 80, 160)
    gradient_weight: float = 0.5
    variation_weight: float = 0.25
    prior_weight: float = 0.05
    inner_fraction: float = 0.6

    def __post_init__(self):
        if not self.sides or self.sides[0] != 112 or len(set(self.sides)) != len(self.sides):
            raise ValueError("Candidate sides must start with 112 and be unique")
        if any(side <= 0 or side > 288 for side in self.sides):
            raise ValueError("Candidate sides must lie in (0, 288]")
        if not 0 < self.inner_fraction < 1:
            raise ValueError("inner_fraction must lie in (0, 1)")


def reference_theta(actions, patch_size, image_size):
    batchsize = actions.size(0)
    theta = torch.zeros((batchsize, 2, 3), device=actions.device)
    patch_scale = torch.ones_like(actions[:, 2:4])
    patch_coordinate = actions[:, :2] * (image_size - patch_size * patch_scale)
    x1 = patch_coordinate[:, 1]
    x2 = x1 + patch_size * patch_scale[:, 1]
    y1 = patch_coordinate[:, 0]
    y2 = y1 + patch_size * patch_scale[:, 0]
    theta[:, 0, 0] = patch_size * patch_scale[:, 1] / image_size
    theta[:, 1, 1] = patch_size * patch_scale[:, 0] / image_size
    theta[:, 0, 2] = -1 + (x1 + x2) / image_size
    theta[:, 1, 2] = -1 + (y1 + y2) / image_size
    return theta


def sample_geometry(images, theta, output_size, feature_size):
    batchsize = images.shape[0]
    pixel_grid = F.affine_grid(
        theta.float(), (batchsize, 1, output_size, output_size), align_corners=False
    )
    patches = F.grid_sample(images, pixel_grid, mode="bicubic", align_corners=False)
    context_grid = F.affine_grid(
        theta.float(), (batchsize, 1, feature_size, feature_size), align_corners=False
    )
    recover_grid = ((context_grid + 1) / 2 * (feature_size - 1)).permute(0, 3, 1, 2)
    return patches, context_grid, recover_grid


def rgb_integral(images):
    mean = images.new_tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1)
    std = images.new_tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1)
    rgb = (images.float() * std.float() + mean.float()).clamp(0, 1)
    rgb = F.avg_pool2d(rgb, 3, stride=1, padding=1, count_include_pad=False)
    dx = F.pad((rgb[:, :, :, 1:] - rgb[:, :, :, :-1]).abs().mean(1, keepdim=True), (0, 1, 0, 0))
    dy = F.pad((rgb[:, :, 1:, :] - rgb[:, :, :-1, :]).abs().mean(1, keepdim=True), (0, 0, 0, 1))
    packed = torch.cat((rgb, rgb.square(), (dx + dy) / 2), dim=1)
    return F.pad(packed.cumsum(2).cumsum(3), (1, 0, 1, 0))


def window_stats(integral, centers_xy, sides):
    height = integral.shape[-2] - 1
    width = integral.shape[-1] - 1
    half = sides / 2
    x1 = torch.ceil(centers_xy[:, 0:1] - half - 0.5).long().clamp(0, width)
    x2 = torch.ceil(centers_xy[:, 0:1] + half - 0.5).long().clamp(0, width)
    y1 = torch.ceil(centers_xy[:, 1:2] - half - 0.5).long().clamp(0, height)
    y2 = torch.ceil(centers_xy[:, 1:2] + half - 0.5).long().clamp(0, height)
    flat = integral.flatten(2)

    def corner(x, y):
        indices = (y * (width + 1) + x).unsqueeze(1).expand(-1, flat.shape[1], -1)
        return flat.gather(2, indices)

    sums = corner(x2, y2) - corner(x1, y2) - corner(x2, y1) + corner(x1, y1)
    area = ((x2 - x1) * (y2 - y1)).clamp_min(1).unsqueeze(1)
    return sums / area, area


def color_scores(integral, centers_xy, sides, config):
    outer, outer_area = window_stats(integral, centers_xy, sides)
    inner, inner_area = window_stats(integral, centers_xy, sides * config.inner_fraction)
    ring_mean = (outer[:, :3] * outer_area - inner[:, :3] * inner_area) / (outer_area - inner_area).clamp_min(1)
    contrast = ((inner[:, :3] - ring_mean).square().mean(1)).sqrt()
    variation = (inner[:, 3:6] - inner[:, :3].square()).clamp_min(0).sqrt().mean(1)
    gradient = outer[:, 6]
    prior = (sides / 112).log().abs()
    return contrast + config.gradient_weight * gradient - config.variation_weight * variation - config.prior_weight * prior


def candidate_geometry(theta, sides, image_size):
    centers = (theta[:, :, 2] + 1) * image_size / 2
    margin = torch.stack((centers[:, 0], centers[:, 1], image_size - centers[:, 0], image_size - centers[:, 1]), dim=1).amin(1, keepdim=True)
    feasible = sides / 2 <= margin + 1e-5
    feasible[:, 0] = True
    return centers, feasible


class RGBScaleDeiTS(dynamic_deitS):
    def __init__(self, *args, scale_mode="rgb", scale_config=None, scale_seed=42, **kwargs):
        super().__init__(*args, **kwargs)
        if scale_mode not in ("fixed", "rgb", "random"):
            raise ValueError("scale_mode must be fixed, rgb or random")
        if self.focus_patch_size != 112:
            raise ValueError("This experiment preserves the 112-pixel local encoder")
        self.scale_mode = scale_mode
        self.scale_config = scale_config or ScaleConfig()
        self.scale_seed = scale_seed
        self.crop_trace = []
        self._integral = None
        self._generator = None

    def reset_scale_seed(self, seed):
        self.scale_seed = int(seed)
        self._generator = None

    def forward_backbone(self, imgs, seq_l=4, ppo_std_this_iter=None):
        if self.training:
            raise RuntimeError("The RGB scale prototype is inference-only; call eval()")
        self.crop_trace = []
        self._integral = None
        try:
            outputs = super().forward_backbone(imgs, seq_l, ppo_std_this_iter)
            outputs["crop_trace"] = self.crop_trace
            return outputs
        finally:
            self._integral = None

    def get_img_patches(self, input_frames, actions, patch_size, image_size):
        if input_frames.shape[-2:] != (image_size, image_size):
            raise ValueError("Square inputs are required")
        theta = reference_theta(actions, patch_size, image_size)
        sides = theta.new_tensor(self.scale_config.sides).unsqueeze(0)
        centers, feasible = candidate_geometry(theta, sides, image_size)
        if self.scale_mode == "fixed":
            selected = torch.zeros(input_frames.shape[0], device=input_frames.device, dtype=torch.long)
            scores = torch.zeros_like(feasible, dtype=torch.float32)
        elif self.scale_mode == "random":
            if self._generator is None:
                self._generator = torch.Generator(device=input_frames.device).manual_seed(self.scale_seed)
            scores = torch.rand(feasible.shape, device=input_frames.device, generator=self._generator)
            selected = scores.masked_fill(~feasible, -torch.inf).argmax(1)
        else:
            with torch.autocast(device_type=input_frames.device.type, enabled=False):
                if self._integral is None:
                    self._integral = rgb_integral(input_frames.float())
                scores = color_scores(self._integral, centers.float(), sides.float(), self.scale_config)
                selected = scores.masked_fill(~feasible, -torch.inf).argmax(1)
        chosen = sides.expand(input_frames.shape[0], -1).gather(1, selected.unsqueeze(1)).squeeze(1)
        actual_theta = theta.clone()
        scaled = chosen / image_size
        actual_theta[:, 0, 0] = torch.where(selected == 0, theta[:, 0, 0], scaled)
        actual_theta[:, 1, 1] = torch.where(selected == 0, theta[:, 1, 1], scaled)
        self.crop_trace.append({
            "side": chosen.detach(),
            "center_xy": centers.detach(),
            "scores": scores.detach(),
            "feasible": feasible.detach(),
            "theta": actual_theta.detach(),
        })
        if self.scale_mode == "fixed":
            return super().get_img_patches(input_frames, actions, patch_size, image_size)
        return sample_geometry(input_frames, actual_theta, patch_size, self.glance_feature_size)
