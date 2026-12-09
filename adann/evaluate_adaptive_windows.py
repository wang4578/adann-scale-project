import argparse
import csv
import gzip
import json
from functools import partial
from pathlib import Path
import warnings

import numpy as np
import torch

from collect_architecture_trace import score_heads
from evaluate_adaptive_readouts import read_json, split_masks, write_json
from evaluate_full_second96 import load_index
from evaluate_learned_scale import build_batches, paired_class_stats, sha256
from evaluate_rgb_scale import MODEL_CONFIG, forward
from evaluate_view_fusion import current_plan, decide
from models.dynamic_deitS import dynamic_deitS
from models.rgb_scale import ScaleConfig, candidate_geometry, color_scores, reference_theta, rgb_integral, sample_geometry, window_stats


SIDES = (112, 80, 96, 128, 144, 160)
ACTIONS = (2, 3, 5)
CONTROLS = ("fixed112", "fixed_second96", "random_legal")
POLICIES = ("rgb_80_112_160", "rgb_coverage", "uncertain_wider", "uncertain_tighter",
            "texture_span", "confidence_texture_span", "learned_all_loose", "learned_all_strict",
            "learned_last", "learned_late")
METHODS = (*CONTROLS, *POLICIES)


class AdaptiveWindowDeiTS(dynamic_deitS):
    def __init__(self):
        super().__init__(**MODEL_CONFIG)
        self.method = "fixed112"
        self.trial = None
        self.learned = None
        self.frame_ids = None
        self.trace = []
        self.colors = None
        self.previous_scores = None
        self.global_reference = None
        self.config = ScaleConfig(sides=SIDES)
        for head in self.policy_net_head:
            head.register_forward_hook(self.save_scores)

    def save_scores(self, module, inputs, result):
        self.previous_scores = result

    def infer_focus_net_only(self, imgs):
        if self.global_reference is not None:
            return self.global_reference
        return super().infer_focus_net_only(imgs)

    def run(self, images, ids, method, trial=None, global_reference=None):
        self.colors = None
        self.trace = []
        self.method = method
        self.frame_ids = ids
        self.trial = trial
        self.global_reference = global_reference
        try:
            scores = score_heads(forward(self, images, 4, images.device))
        finally:
            self.global_reference = None
            self.colors = None
        if len(self.trace) != 4:
            raise ValueError("Expected precisely four local observations")
        return scores, self.trace

    def confidence(self):
        probabilities = self.previous_scores.float().softmax(1)
        top = probabilities.topk(2, dim=1).values
        margin = top[:, 0] - top[:, 1]
        entropy = -(probabilities * probabilities.clamp_min(1e-12).log()).sum(1) / np.log(1000)
        return top[:, 0], margin, entropy

    def overlap(self, center, candidates):
        if not self.trace:
            return center.new_zeros((len(center), len(SIDES)))
        a = candidates.view(1, -1, 1) * 0.5
        result = []
        for item in self.trace:
            b = item["side"][:, None, None] * 0.5
            other = item["center"][:, None, :]
            here = center[:, None, :]
            inter = (torch.minimum(here + a, other + b) - torch.maximum(here - a, other - b)).clamp_min(0).prod(2)
            result.append(inter / (candidates.square() + item["side"][:, None].square() - inter).clamp_min(1))
        return torch.stack(result).amax(0)

    def appearance(self, images, center, candidates):
        if self.colors is None:
            self.colors = rgb_integral(images.float())
        outer, area = window_stats(self.colors, center, candidates)
        inner, inner_area = window_stats(self.colors, center, candidates * self.config.inner_fraction)
        ring = (outer[:, :3] * area - inner[:, :3] * inner_area) / (area - inner_area).clamp_min(1)
        contrast = ((inner[:, :3] - ring).square().mean(1)).sqrt()
        variation = (inner[:, 3:6] - inner[:, :3].square()).clamp_min(0).sqrt().mean(1)
        return contrast, variation, outer[:, 6], outer[:, 6] * area[:, 0]

    def describe(self, images, center, candidates, max_side):
        contrast, variation, gradient, mass = self.appearance(images, center, candidates)
        peak, margin, entropy = self.confidence()
        overlap = self.overlap(center, candidates)
        features = torch.cat((center / images.shape[-1], (max_side / images.shape[-1])[:, None],
                              torch.stack((peak, margin, entropy), 1), contrast, variation, gradient, overlap), 1)
        return features, contrast, variation, gradient, mass, overlap, margin, entropy

    def choose(self, images, center, candidates, feasible, max_side, step, features):
        batch = len(images)
        original = center.new_full((batch,), 112)
        method = self.method
        if method in ("fixed112", "probe"):
            if self.trial is None or self.trial[0] != step:
                return original
            option = self.trial[1]
            return torch.where(feasible[:, option], candidates[option], original)
        if method == "fixed_second96":
            return torch.where(feasible[:, 2], candidates[2], original) if step == 1 else original
        if method == "random_legal":
            offsets = torch.arange(len(SIDES), device=images.device)
            seeds = self.frame_ids[:, None] * 1103515245 + offsets * 134775813 + 214013 * (step + 1)
            seeds = ((seeds ^ (seeds >> 16)) * 1103515245) & 0x7FFFFFFF
            return candidates[seeds.masked_fill(~feasible, -1).argmax(1)]
        if method.startswith("uncertain_"):
            _, margin, entropy = self.confidence()
            ratio = (0.5 * entropy + 0.5 * (1 - margin)).clamp(0, 1)
            ratio = ratio if method == "uncertain_wider" else 1 - ratio
            return (80 + 80 * ratio).minimum(max_side)
        if features is None:
            features = self.describe(images, center, candidates, max_side)
        values, contrast, variation, gradient, mass, overlap, margin, entropy = features
        if method.startswith("learned_"):
            if (method == "learned_last" and step != 3) or (method == "learned_late" and step < 2):
                return original
            norm = (values - self.learned["mean"][step]) / self.learned["std"][step]
            norm = norm.clamp(-6, 6)
            evidence = torch.cat((norm, 1 / (1 + norm.square()), torch.ones_like(norm[:, :1])), 1)
            value = (evidence @ self.learned["weight"][step]).masked_fill(~feasible[:, ACTIONS], -torch.inf)
            best, index = value.max(1)
            threshold = 0.08 if method == "learned_all_strict" else 0.02
            return torch.where(best > threshold, candidates[list(ACTIONS)][index], original)
        if method in ("texture_span", "confidence_texture_span"):
            order = candidates.argsort()
            sides = candidates[order]
            energy = mass[:, order].cummax(1).values
            fraction = (0.47 + 0.29 * entropy - 0.12 * margin).clamp(0.42, 0.77) if method == "confidence_texture_span" else 0.63
            target = energy[:, -1] * fraction
            hi = (energy >= target[:, None]).to(torch.int32).argmax(1)
            row = torch.arange(batch, device=images.device)
            lo = (hi - 1).clamp_min(0)
            alpha = ((target - energy[row, lo]) / (energy[row, hi] - energy[row, lo]).clamp_min(1e-6)).clamp(0, 1)
            size = (sides[lo] + alpha * (sides[hi] - sides[lo])).minimum(max_side)
            return torch.where(energy[:, -1] > 1e-4, size, original)
        score = contrast + 0.5 * gradient - 0.25 * variation - 0.05 * (candidates / 112).log().abs()
        if method == "rgb_coverage":
            score = score - 0.08 * overlap
        else:
            allowed = (candidates == 112) | (candidates == 80) | (candidates == 160)
            feasible = feasible & allowed
        return candidates[score.masked_fill(~feasible, -torch.inf).argmax(1)]

    def get_img_patches(self, images, actions, patch_size, image_size):
        theta = reference_theta(actions, patch_size, image_size)
        candidates = theta.new_tensor(SIDES)
        center, feasible = candidate_geometry(theta, candidates.unsqueeze(0), image_size)
        room = torch.cat((center, image_size - center), 1).min(1).values * 2
        max_side = room.clamp(80, 160)
        step = len(self.trace)
        measurements = None
        with torch.autocast(device_type=images.device.type, enabled=False):
            if self.method == "fixed112" and self.trial is not None:
                measurements = self.describe(images, center, candidates, max_side)
            side = self.choose(images, center, candidates, feasible, max_side, step, measurements)
        self.trace.append({"side": side.detach(), "center": center.detach(), "feasible": feasible.detach(),
                           "features": None if measurements is None else measurements[0].detach()})
        always_original = (
            self.method == "fixed112" or (self.method == "probe" and self.trial[0] != step)
            or (self.method == "fixed_second96" and step != 1)
        )
        if always_original:
            return super().get_img_patches(images, actions, patch_size, image_size)
        scale = side / image_size
        for axis in range(2):
            theta[:, axis, axis] = torch.where(side == 112, theta[:, axis, axis], scale)
        return sample_geometry(images, theta, patch_size, self.glance_feature_size)


def fused(scores, plan):
    return decide(scores[:, plan["heads"]], plan)


def reward(scores, targets, plan):
    output = fused(scores, plan)
    if plan["recipe"] in ("confidence_gate", "probability_mean", "probabilities"):
        logs = output.clamp_min(1e-8).log()
    else:
        logs = output.log_softmax(1)
    truth = logs.gather(1, targets[:, None])[:, 0]
    return truth, output.argmax(1) == targets


def atomic_npz(path, **fields):
    temp = path.with_suffix(".partial")
    with temp.open("wb") as f:
        np.savez_compressed(f, **fields)
    temp.replace(path)


def batches_for(rows, selected, args, chunk=768):
    for start in range(0, len(selected), chunk):
        chosen = selected[start:start + chunk]
        paths = [args.data / rows[i]["relative_path"] for i in chosen]
        for positions, images in build_batches(paths, args.batch_size):
            yield chosen[positions], images


def collect_fit(args, rows, indices, labels, model, plan, device):
    out = args.out / f"probe-{args.part}.npz"
    if out.is_file():
        raise FileExistsError(out)
    chunks = []
    for ids, images in batches_for(rows, indices, args):
        x = images.to(device)
        ids_t = torch.tensor(ids, device=device)
        y = torch.tensor(labels[ids], device=device, dtype=torch.long)
        heads, trace = model.run(x, ids_t, "fixed112", trial=(-1, 0))
        base_log, base_right = reward(heads, y, plan)
        feats = torch.stack([item["features"] for item in trace], dim=1)
        feasible = torch.stack([item["feasible"][:, ACTIONS] for item in trace], dim=1)
        utility = torch.zeros((len(x), 4, len(ACTIONS)), device=device)
        for step in range(4):
            for column, action in enumerate(ACTIONS):
                alt, _ = model.run(x, ids_t, "probe", (step, action), global_reference=heads[:, 5])
                log_prob, right = reward(alt, y, plan)
                utility[:, step, column] = (log_prob - base_log).clamp(-2, 2) * 0.35 + right.float() - base_right.float()
        chunks.append((ids, feats.cpu().numpy(), feasible.cpu().numpy(), utility.cpu().numpy()))
        if len(chunks) % 8 == 0 or len(chunks) * args.batch_size >= len(indices):
            print("WINDOW_COUNTERFACTUAL", args.part, min(len(chunks) * args.batch_size, len(indices)), len(indices), flush=True)
    ids, x, feasible, utility = (np.concatenate(parts) for parts in zip(*chunks))
    atomic_npz(out, ids=ids, features=x, feasible=feasible, utility=utility)


def fit_policy(args, indices):
    blocks = []
    for part in range(args.parts):
        with np.load(args.out / f"probe-{part}.npz", allow_pickle=False) as f:
            blocks.append(tuple(f[key] for key in ("ids", "features", "feasible", "utility")))
    ids, x, legal, utility = (np.concatenate(parts) for parts in zip(*blocks))
    np.testing.assert_array_equal(indices, ids)
    if not np.isfinite(x).all() or not np.isfinite(utility).all():
        raise ValueError("Counterfactual training arrays must be finite")
    mean = x.mean(0)
    std = np.maximum(x.std(0), 1e-3)
    norm = ((x - mean) / std).clip(-6, 6).astype(np.float64)
    design = np.concatenate((norm, 1 / (1 + norm**2), np.ones_like(norm[:, :, :1])), axis=2)
    weight = np.empty((4, design.shape[-1], len(ACTIONS)), dtype=np.float32)
    for step in range(4):
        for option in range(len(ACTIONS)):
            mask = legal[:, step, option]
            features = design[mask, step]
            target = utility[mask, step, option].astype(np.float64)
            regularizer = np.eye(features.shape[1]) * 20
            regularizer[-1, -1] = 0.1
            weight[step, :, option] = np.linalg.solve(features.T @ features + regularizer, features.T @ target)
    atomic_npz(args.out / "learned.npz", mean=mean, std=std, weight=weight)
    print("WINDOW_POLICY_FIT", len(ids), legal.sum(axis=0).tolist(), flush=True)


def infer(args, rows, indices, labels, model, plan, device, names, phase):
    output = args.out / f"{phase}-{args.part}.npz"
    if output.is_file():
        raise FileExistsError(output)
    data = {name: [] for name in names}
    for batch, (ids, images) in enumerate(batches_for(rows, indices, args)):
        x = images.to(device)
        ids_t = torch.tensor(ids, device=device)
        original, trace = model.run(x, ids_t, "fixed112")
        for name in names:
            heads, trace = (original, [dict(side=x.new_full((len(x),), 112)) for _ in range(4)]) if name == "fixed112" else model.run(x, ids_t, name, global_reference=original[:, 5])
            combo = fused(heads, plan).topk(5, 1).indices
            terminal = heads[:, 4].topk(5, 1).indices
            side = torch.stack([slot["side"] for slot in trace], 1)
            data[name].append((combo.cpu().numpy().astype(np.int16), terminal.cpu().numpy().astype(np.int16), side.cpu().numpy()))
        if (batch + 1) % 12 == 0:
            print("WINDOW_RUN", phase, args.part, min((batch + 1) * args.batch_size, len(indices)), len(indices), flush=True)
    packed = {"ids": indices}
    for name, parts in data.items():
        for key, series in zip(("fused", "terminal", "sides"), zip(*parts)):
            packed[f"{name}_{key}"] = np.concatenate(series)
    atomic_npz(output, **packed)


def load_parts(args, phase, indices):
    blocks = []
    for i in range(args.parts):
        with np.load(args.out / f"{phase}-{i}.npz", allow_pickle=False) as f:
            blocks.append({name:f[name] for name in f.files})
    merged = {k: np.concatenate([b[k] for b in blocks]) for k in blocks[0]}
    np.testing.assert_array_equal(indices, merged.pop("ids"))
    return merged


def scores_for(indices, data, names, labels, groups, seen, phase):
    outcomes = {}
    y = labels[indices]
    sets = {"all":np.ones(len(indices), dtype=bool)}
    if phase == "full":
        sets.update(unseen=~seen[indices], previously_used=seen[indices])
    for label in ("small", "large"):
        sets[label] = groups[indices] == label
    for name in names:
        subsets = {}
        for subset, mask in sets.items():
            if not mask.any():
                continue
            modes = {}
            for recipe in ("terminal", "fused"):
                ranks = data[f"{name}_{recipe}"][mask]
                reference = data[f"fixed112_{recipe}"][mask]
                truth = y[mask]
                right = ranks[:, 0] == truth
                base = reference[:, 0] == truth
                d = {"top1":float(right.mean() * 100), "top5":float((ranks == truth[:, None]).any(1).mean() * 100),
                     "corrected":int((right & ~base).sum()), "regressed":int((base & ~right).sum()),
                     "delta_pp":float((right.mean() - base.mean()) * 100)}
                if name != "fixed112":
                    d["paired"] = paired_class_stats(base, right, truth)
                modes[recipe] = d
            subsets[subset] = {"n":int(mask.sum()), **modes}
        sides = data[f"{name}_sides"]
        outcomes[name] = {"scores":subsets, "mean_side_per_eye":sides.mean(0).tolist(),
                          "changed_fraction_per_eye":(np.abs(sides-112) > 1e-4).mean(0).tolist(),
                          "four_eye_total_varies":float((sides.max(1)-sides.min(1) > 1e-4).mean())}
    return outcomes


def archive(args, rows, masks, indices, groups, data, names, phase):
    destination = args.out / f"{phase}-predictions.csv.gz"
    fields = [f"{name}_{measure}_{i+1}" for name in names for measure, width in (("fused", 5), ("terminal", 5), ("sides", 4)) for i in range(width)]
    with gzip.open(destination, "wt", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("id", "filename", "class_index", "split", "project_group", *fields))
        for j, i in enumerate(indices):
            row = rows[i]
            part = "fit" if masks["fit"][i] else ("calibration" if masks["calibration"][i] else "unseen")
            predictions = [item for name in names for measure in ("fused", "terminal", "sides")
                           for item in data[f"{name}_{measure}"][j].round(3).tolist()]
            writer.writerow((row["validation_id"], row["filename"], row["class_index"], part, groups[i], *predictions))
    return sha256(destination)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("collect", "fit", "pilot", "select", "full", "summarize"), required=True)
    for key in ("data", "checkpoint", "fusion", "manifest", "out"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    if not 0 <= args.part < args.parts:
        parser.error("part must be in [0, parts)")
    warnings.filterwarnings("ignore", message=r".*autocast.*")
    warnings.filterwarnings("ignore", message=r"Default grid_sample.*")
    torch.set_num_threads(3)
    args.out.mkdir(parents=True, exist_ok=True)
    index = args.data / "validation-index.jsonl"
    seen = args.data / "full_seen.txt"
    rows = load_index(index)
    masks = split_masks(rows, seen)
    labels = np.asarray([r["class_index"] for r in rows], dtype=np.int64)
    with args.manifest.open(encoding="utf-8-sig", newline="") as source:
        groups_by_file = {row["filename"]:row["group"] for row in csv.DictReader(source)}
    groups = np.array([groups_by_file.get(row["filename"], "") for row in rows])
    fit = np.flatnonzero(masks["fit"])
    pilot = np.flatnonzero(masks["calibration"])
    full = np.arange(len(rows))
    config = {"dataset":sha256(index), "seen":sha256(seen), "checkpoint":sha256(args.checkpoint),
              "fusion":sha256(args.fusion), "source":sha256(Path(__file__)), "sides":list(SIDES),
              "supervised_sides":[SIDES[i] for i in ACTIONS], "fit_n":len(fit), "pilot_n":len(pilot),
              "holdout_n":int(masks["unseen"].sum()), "batch_size":args.batch_size,
              "selection":"Two adaptive procedures with highest calibration fused Top-1, with terminal Top-1 as tiebreaker"}
    if args.phase == "fit":
        fit_policy(args, fit)
        return
    frozen = args.out / "window-selection.json"
    if args.phase == "select":
        data = load_parts(args, "pilot", pilot)
        result = scores_for(pilot, data, METHODS, labels, groups, masks["previously_used"], "pilot")
        candidates = sorted(POLICIES, key=lambda name:(
            -result[name]["scores"]["all"]["fused"]["top1"],
            -result[name]["scores"]["all"]["terminal"]["top1"], name))
        plan = {"config":config, "pilot":result, "selected":candidates[:2],
                "prediction_sha256":archive(args, rows, masks, pilot, groups, data, METHODS, "pilot")}
        write_json(frozen, plan)
        print("WINDOW_SELECTED", plan["selected"], flush=True)
        return
    if args.phase in ("full", "summarize"):
        selection = read_json(frozen)
        if selection["config"] != config:
            raise ValueError("The evaluation configuration differs from development")
        names = ("fixed112", "fixed_second96", *selection["selected"])
    if args.phase == "summarize":
        data = load_parts(args, "full", full)
        result = scores_for(full, data, names, labels, groups, masks["previously_used"], "full")
        write_json(args.out / "window-results.json", {
            "config":config, "full":result, "selected":selection["selected"], "pilot":selection["pilot"],
            "prediction_sha256":archive(args, rows, masks, full, groups, data, names, "full"),
            "pilot_prediction_sha256":selection["prediction_sha256"]})
        print("WINDOW_FULL_DONE", len(full), flush=True)
        return
    device = torch.device("cuda:0")
    model = AdaptiveWindowDeiTS()
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True)["model"], strict=True)
    model.eval().to(device)
    plan = current_plan(read_json(args.fusion))
    if args.phase == "collect":
        collect_fit(args, rows, np.array_split(fit, args.parts)[args.part], labels, model, plan, device)
        return
    with np.load(args.out / "learned.npz", allow_pickle=False) as f:
        model.learned = {key:torch.from_numpy(f[key]).to(device) for key in f.files}
    if args.phase == "pilot":
        infer(args, rows, np.array_split(pilot, args.parts)[args.part], labels, model, plan, device, METHODS, "pilot")
    else:
        infer(args, rows, np.array_split(full, args.parts)[args.part], labels, model, plan, device, names, "full")


if __name__ == "__main__":
    main()
