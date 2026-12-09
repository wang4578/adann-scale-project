import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from evaluate_learned_scale import assign_splits, build_batches, paired_stats, save, sha256
from evaluate_rgb_scale import MODEL_CONFIG, forward
from models.rgb_scale import RGBScaleDeiTS, candidate_geometry, color_scores, reference_theta, rgb_integral, sample_geometry


class SecondRGBGate(RGBScaleDeiTS):
    def __init__(self):
        super().__init__(scale_mode="fixed", **MODEL_CONFIG)
        self.margin = None

    def get_img_patches(self, images, actions, patch_size, image_size):
        if not self.crop_trace or self.margin is None:
            return super().get_img_patches(images, actions, patch_size, image_size)
        theta = reference_theta(actions, patch_size, image_size)
        sides = theta.new_tensor(self.scale_config.sides).unsqueeze(0)
        centers, feasible = candidate_geometry(theta, sides, image_size)
        with torch.autocast(device_type=images.device.type, enabled=False):
            scores = color_scores(rgb_integral(images.float()), centers.float(), sides.float(), self.scale_config)
            best, index = scores.masked_fill(~feasible, -torch.inf).max(1)
            gap = best - scores[:, 0]
            selected = torch.where(gap > self.margin, index, 0)
        chosen = sides[0, selected]
        self.crop_trace.append({"side": chosen.detach(), "gap": gap.detach()})
        for axis in (0, 1):
            theta[:, axis, axis] = torch.where(selected == 0, theta[:, axis, axis], chosen / image_size)
        return sample_geometry(images, theta, patch_size, self.glance_feature_size)


def evaluate(model, batches, device, margin):
    model.margin = margin
    predicted, gaps, sizes, first_actions = [], [], [], []
    for ids, images in batches:
        result = forward(model, images.to(device), 2, device)
        first, second = result["crop_trace"]
        assert (first["side"] == 112).all()
        predicted.append(result["x_focus"][-1].argmax(1).cpu().numpy())
        sizes.append(second["side"].cpu().numpy())
        first_actions.append(result["actions"][0].cpu().numpy())
        if margin is not None:
            gaps.append(second["gap"].cpu().numpy())
    return {
        "prediction": np.concatenate(predicted), "second_side": np.concatenate(sizes),
        "first_action": np.concatenate(first_actions), "gap": np.concatenate(gaps) if gaps else None,
    }


def calibrate(fixed, rgb, labels, groups):
    positive = rgb["gap"][rgb["gap"] > 0]
    if positive.size == 0:
        return None, [{"margin": None, "switched": 0}]
    thresholds = np.unique(np.asarray([0, *np.quantile(positive, [.25, .5, .75, .90]), np.inf], dtype=np.float32))
    records = []
    for threshold in thresholds:
        switched = rgb["gap"] > threshold
        predictions = np.where(switched, rgb["prediction"], fixed["prediction"])
        accuracy = float(np.mean([(predictions[groups == group] == labels[groups == group]).mean()
                                  for group in ("small", "large")]))
        records.append({"margin": float(threshold) if np.isfinite(threshold) else None,
                        "calibration_macro_top1": 100 * accuracy, "switched": int(switched.sum())})
    best = max(records, key=lambda row: (row["calibration_macro_top1"], -row["switched"]))
    return best["margin"], records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.manual_seed(42)

    with (args.data / "manifest.csv").open(encoding="utf-8-sig", newline="") as source:
        rows = list(csv.DictReader(source))
    names = sorted(set(args.labels.read_text().splitlines()))
    classes = {name: index for index, name in enumerate(names)}
    splits = assign_splits(rows, set(args.prior.read_text(encoding="utf-8").splitlines()))
    calibration, test = ([row for row, fold in zip(rows, splits) if fold == name] for name in ("calibration", "test"))
    assert (len(calibration), len(test)) == (767, 762)
    device = torch.device("cuda:0")
    model = SecondRGBGate().eval().to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True)["model"], strict=True)
    calib_batches = build_batches([args.data / "images" / row["filename"] for row in calibration], 32)
    calib_fixed = evaluate(model, calib_batches, device, None)
    calib_rgb = evaluate(model, calib_batches, device, 0.0)
    threshold, grid = calibrate(calib_fixed, calib_rgb, np.array([classes[row["wnid"]] for row in calibration]),
                                np.array([row["group"] for row in calibration]))
    print("LOCKED", threshold, json.dumps(grid), flush=True)
    del calib_batches
    batches = build_batches([args.data / "images" / row["filename"] for row in test], 32)
    fixed = evaluate(model, batches, device, None)
    rgb = evaluate(model, batches, device, 0.0)
    gated = evaluate(model, batches, device, threshold)
    decided = rgb["gap"] > (np.float32(threshold) if threshold is not None else np.inf)
    np.testing.assert_array_equal(gated["prediction"], np.where(decided, rgb["prediction"], fixed["prediction"]))
    np.testing.assert_array_equal(gated["second_side"], np.where(decided, rgb["second_side"], fixed["second_side"]))
    np.testing.assert_array_equal(fixed["first_action"], gated["first_action"])
    outputs = {"fixed112": fixed, "second_rgb": rgb, "thresholded_second_rgb": gated}
    labels = np.array([classes[row["wnid"]] for row in test])
    groups = np.array([row["group"] for row in test])
    wnids = np.array([row["wnid"] for row in test])
    base_correct = fixed["prediction"] == labels
    stats = {}
    for name, result in outputs.items():
        correct = result["prediction"] == labels
        stats[name] = paired_stats(base_correct, correct, groups, wnids, np.ones(len(labels), dtype=bool))
        for group, row in stats[name].items():
            mask = (groups == group) if group != "overall" else np.ones(len(labels), dtype=bool)
            row.update(correct=int(correct[mask].sum()), top1_pct=float(100 * correct[mask].mean()),
                       changed_scale=int((result["second_side"][mask] != 112).sum()))
    with (args.out / "predictions.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("filename", "wnid", "group", "label", "method", "prediction", "second_side"))
        for name, result in outputs.items():
            writer.writerows((row["filename"], row["wnid"], row["group"], y, name, p, side)
                             for row, y, p, side in zip(test, labels, result["prediction"], result["second_side"]))
    metrics = {"calibration_n": len(calibration), "test_n": len(test), "selected_margin": threshold,
               "calibration_grid": grid, "fixations": 2, "gpu": torch.cuda.get_device_name(0),
               "checkpoint_sha256": sha256(args.checkpoint), "manifest_sha256": sha256(args.data / "manifest.csv"),
               "test": stats}
    save(args.out / "metrics.json", metrics)
    print("COMPLETE", json.dumps(metrics), flush=True)


if __name__ == "__main__":
    main()
