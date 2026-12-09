import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import os
from pathlib import Path
import time
import warnings

import numpy as np
from PIL import Image
import torch
from torchvision import transforms

from evaluate_rgb_scale import MODEL_CONFIG, forward, save, sha256
from models.dynamic_deitS import dynamic_deitS
from models.rgb_scale import RGBScaleDeiTS, candidate_geometry, reference_theta, rgb_integral, sample_geometry, window_stats

SIDES = (112, 80, 160)
BASE = "fixed112"
CANDIDATES = (BASE, "first80", "first160_if_fits")
RGB = "rgb_original"
LEARNED = "learned_rgb_glance"
SECOND = (BASE, "second80", "second160_if_fits")
LEARNED_SECOND = "learned_rgb_after_first"
FINE_SIDES = (112, 64, 72, 80, 88, 96, 104, 120, 128, 144, 160)
FINE_POLICY = "learned_fine_second_scale"


def fine_scale_scores(features, mean, scale, weights):
    with torch.autocast(device_type=features.device.type, enabled=False):
        normalized = (features.float() - mean) / scale
        return (normalized.unsqueeze(2) * weights[:-1]).sum(1) + weights[-1]


class FirstScaleDeiTS(RGBScaleDeiTS):
    def __init__(self):
        super().__init__(scale_mode="fixed", **MODEL_CONFIG)
        self.method = BASE
        self.record_features = False
        self.policy = None
        self.glance_logits = None
        self.first_focus_logits = None
        self.capture_second = False
        self.fine_second = None
        self.policy_net_head[0].register_forward_hook(self.capture_glance)
        self.policy_net_head[1].register_forward_hook(self.capture_first_focus)

    def capture_glance(self, module, args, logits):
        self.glance_logits = logits.detach()

    def capture_first_focus(self, module, args, logits):
        self.first_focus_logits = logits.detach()

    def features_at(self, images, centers, sides, logits):
        with torch.autocast(device_type=images.device.type, enabled=False):
            integral = rgb_integral(images.float())
            outer, outer_area = window_stats(integral, centers, sides)
            inner, inner_area = window_stats(integral, centers, sides * self.scale_config.inner_fraction)
            ring = (outer[:, :3] * outer_area - inner[:, :3] * inner_area) / (outer_area - inner_area).clamp_min(1)
            contrast = (inner[:, :3] - ring).square().mean(1).sqrt()
            variation = (inner[:, 3:6] - inner[:, :3].square()).clamp_min(0).sqrt().mean(1)
            gradient = outer[:, 6]
            probabilities = logits.float().softmax(1)
            top = probabilities.topk(2, dim=1).values
            entropy = -(probabilities * probabilities.clamp_min(1e-12).log()).sum(1, keepdim=True)
            center_edge = (centers / images.shape[-1] - 0.5).abs()
            rgb = torch.cat((contrast, variation, gradient), dim=1)
            return torch.cat((rgb, center_edge, top, entropy), dim=1)

    def get_img_patches(self, images, actions, patch_size, image_size):
        first = not self.crop_trace
        if self.method == RGB:
            self.scale_mode = "rgb"
            return super().get_img_patches(images, actions, patch_size, image_size)
        self.scale_mode = "fixed"
        if not first and self.fine_second is not None:
            return self.get_fine_second_patch(images, actions, patch_size, image_size)
        active = self.method not in (*SECOND[1:], LEARNED_SECOND) if first else (
            self.method in (*SECOND[1:], LEARNED_SECOND) or self.capture_second
        )
        if not active or (self.method == BASE and not self.record_features and not self.capture_second):
            return super().get_img_patches(images, actions, patch_size, image_size)
        theta = reference_theta(actions, patch_size, image_size)
        sides = theta.new_tensor(SIDES).unsqueeze(0)
        centers, feasible = candidate_geometry(theta, sides, image_size)
        features = None
        if self.record_features or self.capture_second or self.method in (LEARNED, LEARNED_SECOND):
            logits = self.glance_logits if first else self.first_focus_logits
            features = self.features_at(images, centers, sides, logits)
        selected = torch.zeros(len(images), dtype=torch.long, device=images.device)
        if self.method in (LEARNED, LEARNED_SECOND):
            mean, scale, weights, threshold = self.policy
            with torch.autocast(device_type=images.device.type, enabled=False):
                values = ((features - mean) / scale) @ weights[:-1] + weights[-1]
                values = values.masked_fill(~feasible[:, 1:], -torch.inf)
                best, index = values.max(1)
                selected = torch.where(best > threshold, index + 1, selected)
        elif self.method in CANDIDATES[1:]:
            candidate = CANDIDATES.index(self.method)
            selected = torch.where(feasible[:, candidate], candidate, selected)
        elif self.method in SECOND[1:]:
            candidate = SECOND.index(self.method)
            selected = torch.where(feasible[:, candidate], candidate, selected)
        chosen = sides[0, selected]
        self.crop_trace.append({"side": chosen, "feasible": feasible, "features": features})
        if self.method == BASE:
            return dynamic_deitS.get_img_patches(self, images, actions, patch_size, image_size)
        for axis in (0, 1):
            theta[:, axis, axis] = torch.where(selected == 0, theta[:, axis, axis], chosen / image_size)
        return sample_geometry(images, theta, patch_size, self.glance_feature_size)

    def get_fine_second_patch(self, images, actions, patch_size, image_size):
        theta = reference_theta(actions, patch_size, image_size)
        sides = theta.new_tensor(FINE_SIDES).unsqueeze(0)
        centers, feasible = candidate_geometry(theta, sides, image_size)
        features = None
        if self.fine_second in (112, FINE_POLICY):
            features = self.features_at(images, centers, sides, self.first_focus_logits)
        if self.fine_second == FINE_POLICY:
            mean, scale, weights, threshold = self.policy
            values = fine_scale_scores(features, mean, scale, weights)
            values = values.masked_fill(~feasible[:, 1:], -torch.inf)
            score, index = values.max(1)
            selected = torch.where(score > threshold, index + 1, 0)
        else:
            index = FINE_SIDES.index(self.fine_second)
            selected = torch.where(feasible[:, index], index, 0)
        chosen = sides[0, selected]
        self.crop_trace.append({"side": chosen, "feasible": feasible, "features": features})
        if self.fine_second == 112:
            return dynamic_deitS.get_img_patches(self, images, actions, patch_size, image_size)
        for axis in (0, 1):
            theta[:, axis, axis] = torch.where(selected == 0, theta[:, axis, axis], chosen / image_size)
        return sample_geometry(images, theta, patch_size, self.glance_feature_size)


def assign_splits(rows, excluded):
    classes = sorted({row["wnid"] for row in rows})
    np.random.default_rng(42).shuffle(classes)
    fit_end, calibration_end = int(len(classes) * 0.60), int(len(classes) * 0.80)
    lookup = {
        name: split
        for name_set, split in [
            (classes[:fit_end], "fit"), (classes[fit_end:calibration_end], "calibration"),
            (classes[calibration_end:], "test"),
        ]
        for name in name_set
    }
    return np.array([
        "prior_pilot" if row["filename"] in excluded else lookup[row["wnid"]] for row in rows
    ])


def infer_on_device(model, batches, labels, device, method, capture=False, stage_logits=False, capture_second=False):
    model.method, model.record_features = method, capture
    model.capture_second = capture_second
    result = {key: [] for key in ("top", "log_prob", "first_action", "sides")}
    if stage_logits:
        result["stage_logits"] = []
        result["global_logits"] = []
    if capture:
        result.update(features=[], feasible=[])
    if capture_second:
        result.update(second_features=[], second_feasible=[])
    for indices, images in batches:
        output = forward(model, images.to(device), 2, device)
        heads = output["x_glance"] + output["x_focus"]
        assert all(bool(torch.isfinite(head).all()) for head in heads)
        if stage_logits:
            result["stage_logits"].append(torch.stack(heads, 1).float().cpu().numpy())
            result["global_logits"].append(output["outputs_reg_focus_net"].float().cpu().numpy())
        targets = torch.as_tensor(labels[indices], device=device)
        result["top"].append(torch.stack([head.topk(5, dim=1).indices for head in heads], 1).cpu().numpy())
        result["log_prob"].append(heads[-1].float().log_softmax(1).gather(1, targets[:, None]).squeeze(1).cpu().numpy())
        result["first_action"].append(output["actions"][0].float().cpu().numpy())
        result["sides"].append(torch.stack([r["side"] for r in output["crop_trace"]], 1).cpu().numpy())
        if capture:
            result["features"].append(output["crop_trace"][0]["features"].cpu().numpy())
            result["feasible"].append(output["crop_trace"][0]["feasible"].cpu().numpy())
        if capture_second:
            result["second_features"].append(output["crop_trace"][1]["features"].cpu().numpy())
            result["second_feasible"].append(output["crop_trace"][1]["feasible"].cpu().numpy())
    return {key: np.concatenate(values) for key, values in result.items()}


def infer(model, batches, labels, device, method, capture=False, stage_logits=False, capture_second=False):
    replicas = getattr(model, "inference_replicas", ())
    if not replicas or len(batches) == 1:
        return infer_on_device(model, batches, labels, device, method, capture, stage_logits, capture_second)

    devices = [(model, device), *replicas]
    count = min(len(devices), len(batches))
    partitions = np.linspace(0, len(batches), count + 1, dtype=int)
    for replica, replica_device in devices[1:count]:
        replica.fine_second = model.fine_second
        if model.policy is not None:
            replica.policy = (*[value.to(replica_device) for value in model.policy[:-1]], model.policy[-1])
    with ThreadPoolExecutor(max_workers=count) as executor:
        futures = [executor.submit(
            infer_on_device, selected_model, batches[left:right], labels, selected_device, method,
            capture, stage_logits, capture_second
        ) for (selected_model, selected_device), left, right in zip(devices, partitions, partitions[1:])]
        results = [future.result() for future in futures]
    return {key: np.concatenate([result[key] for result in results]) for key in results[0]}


def fit_selector(features, feasible, targets, right, groups, splits, score=None):
    fit = splits == "fit"
    calibration = splits == "calibration"
    mean = features[fit].mean(0)
    scale = features[fit].std(0).clip(1e-5)
    design = np.column_stack(((features - mean) / scale, np.ones(len(features))))
    grid = []
    best = None
    thresholds = (0.0, .01, .02, .04, .08, .16, 1.0)
    for penalty in (.01, .1, 1.0):
        weights = []
        for side in range(targets.shape[1]):
            mask = fit & feasible[:, side + 1]
            x = design[mask]
            reg = np.eye(x.shape[1]) * (penalty * len(x))
            reg[-1, -1] = 0
            weights.append(np.linalg.solve(x.T @ x + reg, x.T @ targets[mask, side]))
        weights = np.stack(weights, 1)
        estimate = design @ weights if score is None else score(mean, scale, weights)
        values = np.where(feasible[:, 1:], estimate, -np.inf)
        best_action = values.argmax(1) + 1
        for threshold in thresholds:
            action = np.where(values.max(1) > threshold, best_action, 0)
            good = right[np.arange(len(action)), action]
            macro = np.mean([good[calibration & (groups == key)].mean() for key in ("small", "large")])
            changed = int((action[calibration] != 0).sum())
            grid.append({"penalty": penalty, "threshold": threshold, "calibration_macro_top1": float(macro), "calibration_changed": changed})
            key = (round(float(macro), 12), -changed)
            if best is None or key > best[0]:
                best = (key, mean, scale, weights, threshold, action, grid[-1])
    return best[1:], grid


def paired_class_stats(a, b, classes):
    delta = b.astype(int) - a.astype(int)
    _, cls = np.unique(classes, return_inverse=True)
    totals = np.bincount(cls, weights=delta)
    counts = np.bincount(cls)
    samples = np.random.default_rng(42).integers(len(counts), size=(4000, len(counts)))
    boot = 100 * totals[samples].sum(1) / counts[samples].sum(1)
    return {"n": len(a), "corrected": int((~a & b).sum()), "regressed": int((a & ~b).sum()),
            "delta_pp": float(100 * delta.mean()), "ci95_pp": np.percentile(boot, [2.5, 97.5]).tolist()}


def paired_stats(reference, candidate, groups, classes, mask):
    result = {}
    for group in ("overall", "small", "large"):
        use = mask if group == "overall" else mask & (groups == group)
        result[group] = paired_class_stats(reference[use], candidate[use], classes[use])
    return result


def add_second_scale_runs(model, batches, labels, device, groups, splits, runs, out):
    base = runs[BASE]
    for method in SECOND[1:]:
        runs[method] = infer(model, batches, labels, device, method, stage_logits=True)
        assert np.array_equal(runs[method]["stage_logits"][:, :2], base["stage_logits"][:, :2])
        print("INFERENCE_COMPLETE", method, flush=True)
    tops = np.stack([runs[name]["top"] for name in SECOND], 1)
    right = tops[:, :, -1, 0] == labels[:, None]
    log_prob = np.stack([runs[name]["log_prob"] for name in SECOND], 1)
    targets = right[:, 1:].astype(float) - right[:, :1].astype(float)
    targets += .15 * np.clip(log_prob[:, 1:] - log_prob[:, :1], -2, 2)
    (mean, scale, weights, threshold, action, score), grid = fit_selector(
        base["second_features"], base["second_feasible"], targets, right, groups, splits
    )
    model.policy = (*[torch.as_tensor(x, dtype=torch.float32, device=device) for x in (mean, scale, weights)], threshold)
    runs[LEARNED_SECOND] = infer(model, batches, labels, device, LEARNED_SECOND, stage_logits=True)
    rows = np.arange(len(labels))
    assert np.array_equal(runs[LEARNED_SECOND]["top"], tops[rows, action])
    assert (runs[LEARNED_SECOND]["sides"][:, 0] == 112).all()
    assert np.array_equal(runs[LEARNED_SECOND]["sides"][:, 1], np.asarray(SIDES)[action])
    save(out / "second_selector.json", {
        "model": score, "grid_calibration_only": grid, "mean": mean.tolist(),
        "scale": scale.tolist(), "weights": weights.tolist(), "sides": SIDES,
    })
    print("SELECTOR_FROZEN", LEARNED_SECOND, score, flush=True)


def top5(logits):
    candidates = np.argpartition(-logits, 4, axis=1)[:, :5]
    order = np.argsort(-np.take_along_axis(logits, candidates, axis=1), axis=1, kind="stable")
    return np.take_along_axis(candidates, order, axis=1)


def calibrate_logit_mix(runs, labels, groups, splits, out):
    base_names = (BASE, LEARNED_SECOND, *SECOND[1:])
    calibration = splits == "calibration"
    grid = []
    for name in base_names:
        logits = runs[name]["stage_logits"][calibration]
        for glance in (0., .1, .2, .3):
            for first in (0., .1, .2, .3, .4):
                weights = (glance, first, 1. - glance - first)
                mixed = (logits * np.asarray(weights, dtype=np.float32)[None, :, None]).sum(1)
                right = mixed.argmax(1) == labels[calibration]
                accuracy = np.mean([right[groups[calibration] == group].mean() for group in ("small", "large")])
                grid.append({"source": name, "weights": weights, "calibration_macro_top1": float(accuracy)})
    source_sets = ((BASE,), base_names)
    for method, sources in zip(("fixed112_logit_mix", "calibrated_scale_logit_mix"), source_sets):
        choice = max((row for row in grid if row["source"] in sources),
                     key=lambda row: (row["calibration_macro_top1"], row["weights"][-1]))
        source = runs[choice["source"]]
        weights = np.asarray(choice["weights"], dtype=np.float32)
        mixed = (source["stage_logits"] * weights[None, :, None]).sum(1)
        top = source["top"].copy()
        top[:, -1] = top5(mixed)
        runs[method] = {"top": top, "sides": source["sides"]}
        save(out / f"{method}.json", {"chosen": choice, "grid_calibration_only": [
            row for row in grid if row["source"] in sources
        ]})
        print("MIX_FROZEN", method, choice, flush=True)


def blending_features(logits):
    probabilities = logits.softmax(2)
    scores = probabilities.topk(2, dim=2).values
    entropy = -(probabilities * probabilities.clamp_min(1e-12).log()).sum(2)
    prediction = logits.argmax(2)
    agreement = torch.stack(tuple(
        prediction[:, i] == prediction[:, j] for i, j in ((0, 1), (0, 2), (1, 2))
    ), 1)
    return torch.cat((scores.reshape(len(logits), -1), entropy, agreement.float()), 1)


def train_logit_gate(logits, features, labels, fit_indices):
    center = features[fit_indices].mean(0)
    scale = features[fit_indices].std(0).clamp_min(1e-5)
    inputs = (features - center) / scale
    layer = torch.nn.Linear(inputs.shape[1], 3)
    with torch.no_grad():
        layer.weight.zero_()
        layer.bias.copy_(torch.tensor((-2., -1., 1.)))
    optimizer = torch.optim.AdamW(layer.parameters(), lr=.01, weight_decay=.05)
    batch_generator = torch.Generator().manual_seed(317)
    for _ in range(24):
        order = fit_indices[torch.randperm(len(fit_indices), generator=batch_generator)]
        for indices in order.split(128):
            weights = layer(inputs[indices]).softmax(1)
            output = (weights[:, :, None] * logits[indices]).sum(1)
            cross_entropy = torch.nn.functional.cross_entropy(output, labels[indices])
            optimizer.zero_grad()
            cross_entropy.backward()
            optimizer.step()
    with torch.no_grad():
        weights = layer(inputs).softmax(1)
        mixed = (weights[:, :, None] * logits).sum(1).numpy()
    return mixed, {
        "center": center.tolist(), "scale": scale.tolist(), "weights": layer.weight.detach().tolist(),
        "bias": layer.bias.detach().tolist(),
    }


def add_logit_gate(runs, labels, groups, splits, out):
    cal = splits == "calibration"
    fit_indices = torch.as_tensor(np.flatnonzero(splits == "fit"))
    target = torch.as_tensor(labels, dtype=torch.long)
    options = []
    for source in (BASE, LEARNED_SECOND, *SECOND[1:]):
        logits = torch.as_tensor(runs[source]["stage_logits"])
        mixed, parameters = train_logit_gate(logits, blending_features(logits), target, fit_indices)
        top = top5(mixed)
        correct = top[:, 0] == labels
        macro = np.mean([correct[cal & (groups == group)].mean() for group in ("small", "large")])
        options.append((float(macro), source, top, parameters))
    accuracy, source, top, parameters = max(options, key=lambda option: option[0])
    method = "adaptive_stage_logit_mix"
    staged_top = runs[source]["top"].copy()
    staged_top[:, -1] = top
    runs[method] = {"top": staged_top, "sides": runs[source]["sides"]}
    save(out / f"{method}.json", {
        "source": source, "model": parameters, "calibration_macro_top1": accuracy,
        "grid_calibration_only": {name: metric for metric, name, _, _ in options},
    })
    print("MIX_FROZEN", method, source, accuracy, flush=True)


def infer_subset(model, batches, labels, device, method, mask):
    subset = [(indices[mask[indices]], images[mask[indices]]) for indices, images in batches
              if mask[indices].any()]
    return infer(model, subset, labels, device, method, stage_logits=True) if subset else None


def add_scale_fusions(model, batches, labels, device, groups, splits, runs, out):
    calibration = splits == "calibration"
    test = splits == "test"
    base = runs[BASE]
    final = base["stage_logits"][:, -1]
    global_logits = base["global_logits"]
    global_top = base["top"].copy()
    global_top[:, -1] = top5(global_logits)
    runs["full_frame160"] = {"top": global_top, "sides": base["sides"], "output_branch": "full_frame_only"}
    grid = []
    for source in SECOND:
        for weight in (.10, .20, .30, .40, .50, .60):
            local = runs[source]["stage_logits"][:, -1]
            mixed = (1. - weight) * local + weight * global_logits
            correct = mixed.argmax(1) == labels
            macro = np.mean([correct[calibration & (groups == group)].mean() for group in ("small", "large")])
            grid.append({"source": source, "global_weight": weight, "calibration_macro_top1": float(macro)})
    choice = max(grid, key=lambda row: row["calibration_macro_top1"])
    source = runs[choice["source"]]
    weight = choice["global_weight"]
    top = source["top"].copy()
    top[:, -1] = top5((1. - weight) * source["stage_logits"][:, -1] + weight * global_logits)
    runs["local_global_logit_mix"] = {"top": top, "sides": source["sides"], "output_branch": "local_and_full_frame"}
    save(out / "local_global_logit_mix.json", {"chosen": choice, "grid_calibration_only": grid})
    print("MIX_FROZEN", "local_global_logit_mix", choice, flush=True)

    probability = torch.as_tensor(final).softmax(1).amax(1).numpy()
    cached_calibration = {}
    for method, max_share in (("selective_second_scale_fusion", .25), ("dual_second_scale_fusion", 1.)):
        grid = []
        for index, alt in enumerate(SECOND[1:], start=1):
            legal = base["second_feasible"][:, index]
            for threshold in (.05, .1, .2, .3, .4, .55, .7, .85, 1.01):
                if max_share == 1. and threshold != 1.01:
                    continue
                use_alt = calibration & legal & (probability < threshold)
                share = use_alt.sum() / calibration.sum()
                if share > max_share:
                    continue
                key = (alt, np.packbits(use_alt).tobytes())
                if key not in cached_calibration:
                    replay = infer_subset(model, batches, labels, device, alt, use_alt)
                    cached_calibration[key] = replay["stage_logits"][:, -1] if replay is not None else final[use_alt]
                other = cached_calibration[key]
                for weight in (.25, .5, .75):
                    correct = base["top"][:, -1, 0] == labels
                    correct[use_alt] = ((1. - weight) * final[use_alt] + weight * other).argmax(1) == labels[use_alt]
                    macro = np.mean([correct[calibration & (groups == group)].mean() for group in ("small", "large")])
                    grid.append({"alternate": alt, "threshold": threshold, "alternate_weight": weight,
                                 "calibration_share": float(share), "calibration_macro_top1": float(macro)})
        choice = max(grid, key=lambda row: (row["calibration_macro_top1"], -row["calibration_share"]))
        alt = choice["alternate"]
        weight = choice["alternate_weight"]
        use_alt = test & base["second_feasible"][:, SECOND.index(alt)] & (probability < choice["threshold"])
        rerun = infer_subset(model, batches, labels, device, alt, use_alt)
        top = base["top"].copy()
        extra_sides = np.zeros_like(base["sides"])
        if rerun is not None:
            actual = rerun["stage_logits"][:, -1]
            top[use_alt, -1] = top5((1. - weight) * final[use_alt] + weight * actual)
            extra_sides[use_alt] = rerun["sides"]
        runs[method] = {"top": top, "sides": base["sides"], "extra_sides": extra_sides}
        save(out / f"{method}.json", {"chosen": choice, "grid_calibration_only": grid})
        print("MIX_FROZEN", method, choice, flush=True)


def add_fine_scale_runs(model, batches, labels, device, groups, splits, runs, out):
    names = [BASE]
    model.fine_second = 112
    reference = infer(model, batches, labels, device, BASE, capture_second=True)
    assert np.array_equal(reference["top"], runs[BASE]["top"])
    for side in FINE_SIDES[1:]:
        model.fine_second = side
        name = f"fine_second{side}"
        batch_result = infer(model, batches, labels, device, BASE)
        assert np.array_equal(batch_result["top"][:, :2], reference["top"][:, :2])
        assert (batch_result["sides"][:, 0] == 112).all()
        names.append(name)
        runs[name] = batch_result
        print("INFERENCE_COMPLETE", name, flush=True)
    tops = np.stack([runs[name]["top"] for name in names], 1)
    right = tops[:, :, -1, 0] == labels[:, None]
    logp = np.stack([runs[name]["log_prob"] for name in names], 1)
    targets = right[:, 1:].astype(float) - right[:, :1].astype(float)
    targets += .15 * np.clip(logp[:, 1:] - logp[:, :1], -2, 2)
    features = reference["second_features"]
    feasible = reference["second_feasible"]
    calibration_features = torch.as_tensor(features, dtype=torch.float32, device=device)

    def score(mean, scale, weights):
        params = (torch.as_tensor(value, dtype=torch.float32, device=device) for value in (mean, scale, weights))
        return fine_scale_scores(calibration_features, *params).cpu().numpy()

    (mean, scale, weights, threshold, action, info), grid = fit_selector(
        features, feasible, targets, right, groups, splits, score=score
    )
    model.policy = (*[torch.as_tensor(value, dtype=torch.float32, device=device) for value in (mean, scale, weights)], threshold)
    model.fine_second = FINE_POLICY
    runs[FINE_POLICY] = infer(model, batches, labels, device, BASE)
    model.fine_second = None
    np.testing.assert_array_equal(runs[FINE_POLICY]["sides"][:, 1], np.asarray(FINE_SIDES)[action])
    assert np.array_equal(runs[FINE_POLICY]["top"], tops[np.arange(len(labels)), action])
    calibration_scores = {
        name: float(np.mean([
            (runs[name]["top"][mask, -1, 0] == labels[mask]).mean()
            for mask in ((splits == "calibration") & (groups == group) for group in ("small", "large"))
        ])) for name in (*names, FINE_POLICY)
    }
    save(out / "fine_scale_selection.json", {
        "sides": FINE_SIDES, "mean": mean.tolist(), "scale": scale.tolist(),
        "weights": weights.tolist(), "model": info, "grid_calibration_only": grid,
        "calibration_scores": calibration_scores,
        "chosen_by_calibration": max(calibration_scores, key=calibration_scores.get),
    })
    print("SELECTOR_FROZEN", FINE_POLICY, info, flush=True)


def build_batches(paths, batch_size, resize_shorter=311):
    pipeline = transforms.Compose([
        transforms.Resize(resize_shorter, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(288), transforms.ToTensor(),
        transforms.Normalize((.485, .456, .406), (.229, .224, .225)),
    ])
    batches = []
    for start in range(0, len(paths), batch_size):
        indices = np.arange(start, min(start + batch_size, len(paths)))
        images = []
        for index in indices:
            with Image.open(paths[index]) as image:
                images.append(pipeline(image.convert("RGB")))
        batches.append((indices, torch.stack(images)))
    return batches


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--devices", type=int, default=1)
    parser.add_argument("--sweep", action="store_true")
    parser.add_argument("--fine-sweep", action="store_true")
    args = parser.parse_args()
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", message="Default grid_sample")
    torch.set_num_threads(4)
    torch.manual_seed(42)
    device = torch.device("cuda:0")
    if not 1 <= args.devices <= torch.cuda.device_count():
        parser.error(f"Requested {args.devices} GPUs, but {torch.cuda.device_count()} are CUDA-visible")
    args.out.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    with (args.data / "manifest.csv").open(encoding="utf-8-sig", newline="") as source:
        rows = list(csv.DictReader(source))
    excluded = set(args.prior.read_text(encoding="utf-8").splitlines())
    assert len(rows) == len({row["filename"] for row in rows}) == 3665
    class_names = sorted(set(args.labels.read_text().splitlines()))
    assert len(class_names) == 1000
    indices = {name: i for i, name in enumerate(class_names)}
    class_ids = np.array([r["wnid"] for r in rows])
    labels = np.array([indices[name] for name in class_ids])
    groups = np.array([r["group"] for r in rows])
    splits = assign_splits(rows, excluded)
    print("SPLITS", dict(Counter(splits)), flush=True)
    with (args.out / "split.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(("filename", "class", "size", "split"))
        writer.writerows(zip((r["filename"] for r in rows), class_ids, groups, splits))
    batches = build_batches([args.data / "images" / row["filename"] for row in rows], args.batch_size)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)["model"]
    model = FirstScaleDeiTS().eval().to(device)
    model.load_state_dict(checkpoint, strict=True)
    verify = dynamic_deitS(**MODEL_CONFIG).eval().to(device)
    verify.load_state_dict(checkpoint, strict=True)
    verify_batch = batches[0][1][:4].to(device)
    base_result = forward(verify, verify_batch, 2, device)
    new_result = forward(model, verify_batch, 2, device)
    assert all(torch.equal(x, y) for key in ("x_glance", "x_focus", "actions") for x, y in zip(base_result[key], new_result[key]))
    model.inference_replicas = []
    for index in range(1, args.devices):
        replica_device = torch.device(f"cuda:{index}")
        replica = FirstScaleDeiTS().eval().to(replica_device)
        replica.load_state_dict(checkpoint, strict=True)
        model.inference_replicas.append((replica, replica_device))
    del verify, checkpoint, base_result, new_result
    runs = {}
    for method in (*CANDIDATES, RGB):
        runs[method] = infer(model, batches, labels, device, method, capture=method == BASE,
                             stage_logits=args.sweep and method == BASE,
                             capture_second=args.sweep and method == BASE)
        assert np.array_equal(runs[method]["top"][:, 0], runs[BASE]["top"][:, 0])
        assert np.array_equal(runs[method]["first_action"], runs[BASE]["first_action"])
        print("INFERENCE_COMPLETE", method, flush=True)
    base = runs[BASE]
    right = np.stack([runs[name]["top"][:, -1, 0] == labels for name in CANDIDATES], 1)
    log_prob = np.stack([runs[name]["log_prob"] for name in CANDIDATES], 1)
    targets = right[:, 1:].astype(float) - right[:, :1].astype(float) + .15 * np.clip(log_prob[:, 1:] - log_prob[:, :1], -2, 2)
    (mean, scale, weights, threshold, offline_action, chosen), grid = fit_selector(
        base["features"], base["feasible"], targets, right, groups, splits
    )
    print("SELECTOR_FROZEN", chosen, flush=True)
    model.policy = (*[torch.as_tensor(x, dtype=torch.float32, device=device) for x in (mean, scale, weights)], threshold)
    save(args.out / "selector.json", {
        "model": chosen, "grid_calibration_only": grid, "mean": mean.tolist(),
        "scale": scale.tolist(), "weights": weights.tolist(), "sides": SIDES,
        "features": ["contrast_112_80_160", "inner_std_112_80_160", "gradient_112_80_160", "absolute_center_offset_xy", "glance_top1_probability", "glance_top2_probability", "glance_entropy"],
    })
    runs[LEARNED] = infer(model, batches, labels, device, LEARNED)
    selected = np.array([SIDES.index(int(side)) for side in runs[LEARNED]["sides"][:, 0]])
    assert (selected == offline_action).all()
    counterfactual = np.stack([runs[name]["top"] for name in CANDIDATES], 1)
    assert np.array_equal(runs[LEARNED]["top"], counterfactual[np.arange(len(rows)), selected])
    assert (runs[LEARNED]["sides"][:, 1] == 112).all()
    if args.sweep:
        add_second_scale_runs(model, batches, labels, device, groups, splits, runs, args.out)
        calibrate_logit_mix(runs, labels, groups, splits, args.out)
        add_logit_gate(runs, labels, groups, splits, args.out)
        add_scale_fusions(model, batches, labels, device, groups, splits, runs, args.out)
    if args.fine_sweep:
        add_fine_scale_runs(model, batches, labels, device, groups, splits, runs, args.out)
    summary = {
        "dataset_ref": "142cb250dc0248203da6db6914ae68087689a6ed",
        "manifest_sha256": sha256(args.data / "manifest.csv"), "checkpoint_sha256": sha256(args.checkpoint),
        "split_counts": dict(Counter(splits)), "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0),
        "gpu_devices": [torch.cuda.get_device_name(index) for index in range(args.devices)],
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "finetuned_backbone": False, "fixations": 2, "local_encoder_side": 112,
        "fixed112_equal_to_upstream_on_verified_batch": True, "learned_predictions_equal_to_selected_counterfactual": True,
        "calibration_choice": chosen, "test": {}, "paired_vs_fixed112": {},
    }
    test = splits == "test"
    assert all((test & (groups == g)).sum() > 0 for g in ("small", "large"))
    for method, run in runs.items():
        summary["test"][method] = {}
        extra = run.get("extra_sides", np.zeros_like(run["sides"]))
        summary["test"][method]["output_branch"] = run.get("output_branch", "local")
        for group in ("overall", "small", "large"):
            mask = test if group == "overall" else test & (groups == group)
            top = run["top"][mask, -1]
            good = top[:, 0] == labels[mask]
            summary["test"][method][group] = {
                "n": int(mask.sum()), "correct": int(good.sum()), "top1": float(100 * good.mean()),
                "top5": float(100 * (top == labels[mask, None]).any(1).mean()),
                "first_side_counts": dict(Counter(str(int(x)) for x in run["sides"][mask, 0])),
                "second_side_counts": dict(Counter(str(int(x)) for x in run["sides"][mask, 1])),
                "mean_local_observations": float(2. + (extra[mask] != 0).sum(1).mean()),
                "alternate_passes": int((extra[mask, 0] != 0).sum()),
            }
        if method != BASE:
            summary["paired_vs_fixed112"][method] = paired_stats(right[:, 0], run["top"][:, -1, 0] == labels, groups, class_ids, test)
    summary["offline_any_candidate_correct"] = {
        group: int((right.any(1) & test & (groups == group)).sum()) for group in ("small", "large")
    }
    summary["elapsed_seconds"] = time.perf_counter() - start
    with (args.out / "test_predictions.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(("filename", "wnid", "group", "label", "method", "predicted", "first_side", "second_side",
                         "extra_first_side", "extra_second_side", "local_observations"))
        for i in np.flatnonzero(test):
            for method, run in runs.items():
                extra = run["extra_sides"][i] if "extra_sides" in run else (0, 0)
                writer.writerow((rows[i]["filename"], class_ids[i], groups[i], labels[i], method,
                                 run["top"][i, -1, 0], *run["sides"][i], *extra,
                                 2 + sum(side != 0 for side in extra)))
    save(args.out / "metrics.json", summary)
    print("COMPLETE", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
