import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

adann = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(adann))
sys.path.insert(0, str(adann / "models"))

from models.dynamic_deitS import dynamic_deitS
from models.rgb_scale import ScaleConfig, candidate_geometry, color_scores, reference_theta, rgb_integral, sample_geometry


def normalize(rgb):
    mean = rgb.new_tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1)
    std = rgb.new_tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1)
    return (rgb - mean) / std


class CropGeometryTests(unittest.TestCase):
    def test_112_crop_and_both_grids_match_upstream_for_amp_actions(self):
        torch.manual_seed(9)
        image = torch.randn(5, 3, 288, 288)
        config = SimpleNamespace(glance_feature_size=7, focus_feature_size=7)
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            positions = torch.tensor([[0, 0], [1, 1], [0.5, 0.5], [0.37, 0.83], [0.02, 0.97]], dtype=dtype)
            actions = torch.cat((positions, torch.ones_like(positions)), dim=1)
            original = dynamic_deitS.get_img_patches(config, image, actions, 112, 288)
            actual = sample_geometry(image, reference_theta(actions, 112, 288), 112, 7)
            for expected, observed in zip(original, actual):
                self.assertTrue(torch.equal(expected, observed), str(dtype))

    def test_ramp_centers_stay_fixed_when_coverage_changes(self):
        axis = torch.arange(288, dtype=torch.float32) + 0.5
        yy, xx = torch.meshgrid(axis, axis, indexing="ij")
        image = torch.stack((xx, yy, xx + yy)).unsqueeze(0)
        actions = torch.tensor([[0.5, 0.5, 1.0, 1.0]])
        reference = reference_theta(actions, 112, 288)
        spans = []
        for side in (80, 112, 160):
            theta = reference.clone()
            theta[:, 0, 0] = side / 288
            theta[:, 1, 1] = side / 288
            crop, context, recovery = sample_geometry(image, theta, 112, 7)
            self.assertAlmostEqual(crop[0, 0].mean().item(), 144, places=3)
            self.assertAlmostEqual(crop[0, 1].mean().item(), 144, places=3)
            self.assertTrue(torch.allclose(context.mean((1, 2)), torch.zeros(1, 2), atol=1e-7))
            self.assertTrue(torch.allclose(recovery.mean((2, 3)), torch.full((1, 2), 3.0), atol=1e-6))
            spans.append(crop[0, 0, 56, -1].item() - crop[0, 0, 56, 0].item())
        self.assertLess(spans[0], spans[1])
        self.assertLess(spans[1], spans[2])

    def test_uniform_color_prefers_reference_side(self):
        config = ScaleConfig()
        rgb = torch.full((1, 3, 288, 288), 0.4)
        scores = color_scores(rgb_integral(normalize(rgb)), torch.tensor([[144.0, 144.0]]), torch.tensor([config.sides]), config)
        self.assertEqual(scores.argmax(1).item(), 0)

    def test_coherent_small_and_large_color_regions_exercise_different_sides(self):
        config = ScaleConfig()
        selected = []
        for side in (40, 120):
            rgb = torch.zeros(1, 3, 288, 288)
            start = 144 - side // 2
            rgb[:, :, start:start + side, start:start + side] = 1
            scores = color_scores(rgb_integral(normalize(rgb)), torch.tensor([[144.0, 144.0]]), torch.tensor([config.sides]), config)
            selected.append(config.sides[scores.argmax(1).item()])
        self.assertEqual(selected, [80, 160])

    def test_border_windows_keep_centers_and_exclude_large_candidate(self):
        actions = torch.tensor([[0.0, 0.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0], [0.5, 0.5, 1.0, 1.0]])
        theta = reference_theta(actions, 112, 288)
        centers, feasible = candidate_geometry(theta, torch.tensor([[112, 80, 160]]), 288)
        torch.testing.assert_close(centers, torch.tensor([[56.0, 56.0], [232.0, 232.0], [144.0, 144.0]]))
        self.assertEqual(feasible.tolist(), [[True, True, False], [True, True, False], [True, True, True]])

    def test_configuration_rejects_missing_reference_side(self):
        with self.assertRaises(ValueError):
            ScaleConfig(sides=(80, 160))


if __name__ == "__main__":
    torch.set_num_threads(4)
    unittest.main()
