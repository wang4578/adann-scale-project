import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

adann = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(adann))
sys.path.insert(0, str(adann / "models"))

from models.dynamic_deitS import dynamic_deitS
from models.fixed_scale import FixedWindowDeiTS
from models.rgb_scale import ScaleConfig


def fixture(side, policy="pad"):
    return SimpleNamespace(
        window_side=side, border_policy=policy, scale_config=ScaleConfig(),
        crop_trace=[], glance_feature_size=7, focus_feature_size=7,
    )


class FixedScaleTests(unittest.TestCase):
    def test_112_is_original_for_all_action_precisions(self):
        image = torch.randn(3, 3, 288, 288)
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            actions = torch.tensor([[0, 0, 1, 1], [1, 1, 1, 1], [.43, .73, 1, 1]], dtype=dtype)
            config = fixture(112)
            actual = FixedWindowDeiTS.get_img_patches(config, image, actions, 112, 288)
            expected = dynamic_deitS.get_img_patches(config, image, actions, 112, 288)
            for a, b in zip(actual, expected):
                self.assertTrue(torch.equal(a, b))

    def test_strict_160_retains_center_and_records_zero_padding(self):
        image = torch.ones(1, 3, 288, 288)
        actions = torch.tensor([[0.0, 0.0, 1.0, 1.0]])
        config = fixture(160)
        crop, context, recovery = FixedWindowDeiTS.get_img_patches(config, image, actions, 112, 288)
        trace = config.crop_trace[0]
        torch.testing.assert_close(trace["center_xy"], torch.tensor([[56.0, 56.0]]))
        self.assertEqual(trace["side"].item(), 160)
        self.assertFalse(trace["requested_fits"].item())
        self.assertAlmostEqual(trace["padding_fraction"].item(), 1 - (136 / 160) ** 2, places=5)
        self.assertEqual(crop[0, :, 0, 0].tolist(), [0.0, 0.0, 0.0])
        self.assertTrue(torch.allclose(context.mean((1, 2)), trace["theta"][:, :, 2], atol=1e-6))
        self.assertTrue(torch.allclose(recovery.mean((2, 3)), (trace["theta"][:, :, 2] + 1) * 3, atol=1e-6))

    def test_border_fallback_is_112_but_central_window_stays_160(self):
        image = torch.randn(2, 3, 288, 288)
        actions = torch.tensor([[0.0, 0.0, 1.0, 1.0], [.5, .5, 1, 1]])
        config = fixture(160, "fallback")
        actual = FixedWindowDeiTS.get_img_patches(config, image, actions, 112, 288)
        expected = dynamic_deitS.get_img_patches(config, image, actions, 112, 288)
        self.assertEqual(config.crop_trace[0]["side"].tolist(), [112.0, 160.0])
        for a, b in zip(actual, expected):
            self.assertTrue(torch.equal(a[0], b[0]))
        self.assertAlmostEqual(config.crop_trace[0]["padding_fraction"][1].item(), 0.0, places=6)

    def test_each_physical_side_has_fixed_112_encoder_shape(self):
        image = torch.randn(2, 3, 288, 288)
        actions = torch.tensor([[.2, .3, 1, 1], [.5, .5, 1, 1]])
        centers = []
        for side in (80, 112, 160):
            config = fixture(side)
            crop, context, recovery = FixedWindowDeiTS.get_img_patches(config, image, actions, 112, 288)
            self.assertEqual(list(crop.shape), [2, 3, 112, 112])
            self.assertEqual(list(context.shape), [2, 7, 7, 2])
            self.assertEqual(list(recovery.shape), [2, 2, 7, 7])
            self.assertEqual(config.crop_trace[0]["side"].tolist(), [float(side)] * 2)
            centers.append(config.crop_trace[0]["center_xy"])
        self.assertTrue(all(torch.equal(centers[0], c) for c in centers[1:]))

    def test_invalid_configuration_fails_before_model_construction(self):
        with self.assertRaises(ValueError):
            FixedWindowDeiTS(window_side=64)
        with self.assertRaises(ValueError):
            FixedWindowDeiTS(border_policy="shift")


if __name__ == "__main__":
    torch.set_num_threads(4)
    unittest.main()
