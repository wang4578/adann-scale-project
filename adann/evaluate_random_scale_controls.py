import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from evaluate_learned_scale import BASE, RGB, FirstScaleDeiTS, assign_splits, build_batches, save, sha256
from evaluate_rgb_scale import MODEL_CONFIG, forward
from models.dynamic_deitS import dynamic_deitS
from models.rgb_scale import candidate_geometry, reference_theta, sample_geometry


SEEDS = (11, 23, 37, 53, 71)
MASK_BITS = (1, 2, 4)


class RandomControl(FirstScaleDeiTS):
    def __init__(self):
        super().__init__()
        self.noise = None
        self.frequencies = None

    def get_img_patches(self, images, actions, patch_size, image_size):
        if self.noise is None:
            return super().get_img_patches(images, actions, patch_size, image_size)
        step = len(self.crop_trace)
        theta = reference_theta(actions, patch_size, image_size)
        sides = theta.new_tensor(self.scale_config.sides).unsqueeze(0)
        _, feasible = candidate_geometry(theta, sides, image_size)
        if self.frequencies is None:
            weights = feasible.float()
        else:
            mask = (feasible * torch.tensor(MASK_BITS, device=images.device)).sum(1)
            weights = self.frequencies[step, mask] * feasible
            weights = torch.where(weights.sum(1, keepdim=True) > 0, weights, feasible.float())
        cumulative = weights.cumsum(1)
        draw = self.noise[:, step] * cumulative[:, -1]
        index = (cumulative <= draw[:, None]).sum(1).clamp_max(len(MASK_BITS) - 1)
        assert feasible.gather(1, index[:, None]).all()
        chosen = sides[0, index]
        self.crop_trace.append({"side": chosen.detach(), "feasible": feasible.detach()})
        for axis in (0, 1):
            theta[:, axis, axis] = torch.where(index == 0, theta[:, axis, axis], chosen / image_size)
        return sample_geometry(images, theta, patch_size, self.glance_feature_size)


def run(model, batches, device, method, seed=None, frequencies=None):
    model.method = method
    model.frequencies = frequencies
    random = np.random.default_rng(seed)
    collected = {key: [] for key in ("predicted", "sides", "feasible", "first_action")}
    for ids, images in batches:
        model.noise = None if seed is None else torch.as_tensor(random.random((len(ids), 2)), device=device)
        outputs = forward(model, images.to(device), 2, device)
        trace = outputs["crop_trace"]
        assert len(trace) == 2
        collected["predicted"].append(outputs["x_focus"][-1].argmax(1).cpu().numpy())
        collected["sides"].append(torch.stack([item["side"] for item in trace], 1).cpu().numpy())
        collected["feasible"].append(torch.stack([item["feasible"] for item in trace], 1).cpu().numpy())
        collected["first_action"].append(outputs["actions"][0].cpu().numpy())
    model.noise = None
    return {key: np.concatenate(value) for key, value in collected.items()}


def matched_weights(result, sides):
    weights = np.zeros((2, 8, 3), dtype=np.float32)
    masks = result["feasible"] @ np.array(MASK_BITS)
    for step in range(2):
        for mask in range(8):
            choices = result["sides"][masks[:, step] == mask, step]
            weights[step, mask] = [np.sum(choices == side) for side in sides]
    return weights


def group_results(baseline, rgb, random, categories, groups):
    result = {}
    for group in ("overall", "small", "large"):
        mask = np.ones(len(baseline), dtype=bool) if group == "overall" else groups == group
        sizes = len(baseline[mask])
        accuracy = 100 * random[:, mask].mean(1)
        difference = rgb[mask] - random[:, mask].mean(0)
        _, class_index = np.unique(categories[mask], return_inverse=True)
        totals = np.bincount(class_index, weights=difference)
        counts = np.bincount(class_index)
        sample = np.random.default_rng(42).integers(len(counts), size=(4000, len(counts)))
        simulated = 100 * totals[sample].sum(1) / counts[sample].sum(1)
        result[group] = {
            "n": sizes, "fixed112_correct": int(baseline[mask].sum()), "rgb_correct": int(rgb[mask].sum()),
            "random_top1_by_seed": accuracy.tolist(), "random_mean_top1": float(accuracy.mean()),
            "rgb_minus_random_pp": float(100 * difference.mean()),
            "rgb_minus_random_ci95_pp": np.percentile(simulated, [2.5, 97.5]).tolist(),
        }
    return result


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
    splits = assign_splits(rows, set(args.prior.read_text(encoding="utf-8").splitlines()))
    calibration = [row for row, fold in zip(rows, splits) if fold == "calibration"]
    test = [row for row, fold in zip(rows, splits) if fold == "test"]
    assert (len(calibration), len(test)) == (767, 762)
    classes = {name: index for index, name in enumerate(sorted(set(args.labels.read_text().splitlines())))}
    y = np.array([classes[row["wnid"]] for row in test])
    categories = np.array([row["wnid"] for row in test])
    groups = np.array([row["group"] for row in test])

    device = torch.device("cuda:0")
    weights = torch.load(args.checkpoint, map_location="cpu", weights_only=True)["model"]
    model = RandomControl().eval().to(device)
    model.load_state_dict(weights, strict=True)
    official = dynamic_deitS(**MODEL_CONFIG).eval().to(device)
    official.load_state_dict(weights, strict=True)
    test_batches = build_batches([args.data / "images" / row["filename"] for row in test], 32)
    sample = test_batches[0][1][:4].to(device)
    baseline_check, control_check = forward(official, sample, 2, device), forward(model, sample, 2, device)
    assert all(torch.equal(a, b) for key in ("x_glance", "x_focus", "actions")
               for a, b in zip(baseline_check[key], control_check[key]))
    del official, weights, baseline_check, control_check

    calibration_batches = build_batches([args.data / "images" / row["filename"] for row in calibration], 32)
    calibration_rgb = run(model, calibration_batches, device, RGB)
    frequency = matched_weights(calibration_rgb, model.scale_config.sides)
    frequency_gpu = torch.as_tensor(frequency, device=device)
    results = {name: run(model, test_batches, device, name) for name in (BASE, RGB)}
    print("CALIBRATION_LOCKED", frequency.tolist(), flush=True)
    report = {}
    with (args.out / "predictions.csv").open("w", encoding="utf-8", newline="") as target:
        writer = csv.writer(target)
        writer.writerow(("filename", "wnid", "group", "label", "method", "prediction", "first_side", "second_side"))

        def record(method, result):
            assert np.array_equal(result["first_action"], results[BASE]["first_action"])
            writer.writerows((row["filename"], row["wnid"], row["group"], label, method, prediction, *size)
                             for row, label, prediction, size in zip(test, y, result["predicted"], result["sides"]))

        for name, result in results.items():
            record(name, result)
        for family, weights_for_random in (("uniform", None), ("calibration_frequency_matched", frequency_gpu)):
            outcomes = []
            for seed in SEEDS:
                candidate = run(model, test_batches, device, BASE, seed, weights_for_random)
                record(f"{family}_{seed}", candidate)
                outcomes.append(candidate["predicted"] == y)
                print("COMPLETE", family, seed, flush=True)
            report[family] = group_results(results[BASE]["predicted"] == y, results[RGB]["predicted"] == y,
                                           np.stack(outcomes), categories, groups)
    output = {
        "test_n": len(test), "calibration_n": len(calibration), "seeds": SEEDS, "fixations": 2,
        "checkpoint_sha256": sha256(args.checkpoint), "manifest_sha256": sha256(args.data / "manifest.csv"),
        "gpu": torch.cuda.get_device_name(0), "fixed112_matches_official": True,
        "candidate_sides": model.scale_config.sides, "calibration_counts_by_step_and_legal_mask": frequency.tolist(),
        "controls": report,
    }
    save(args.out / "metrics.json", output)
    print("DONE", json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
