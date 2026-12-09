import argparse
import csv
import gzip
from pathlib import Path

import numpy as np
import torch

from evaluate_adaptive_readouts import read_json, score, split_masks, write_json
from evaluate_full_second96 import load_index
from evaluate_learned_scale import paired_class_stats, sha256
from evaluate_rgb_scale import forward
from evaluate_view_fusion import cache_pairs, current_plan, decide, group_masks, validate_cache


def routing_features(probabilities, view_logits):
    values, _ = probabilities.topk(2, dim=1)
    local = view_logits[:, 4].argmax(1)
    global_view = view_logits[:, 5].argmax(1)
    entropy = -(probabilities * probabilities.clamp_min(1e-12).log()).sum(1)
    return torch.stack((values[:, 0], values[:, 0] - values[:, 1], entropy, (local != global_view).float()), 1)


def policy_score(features, policy):
    if policy["method"] == "margin":
        return -features[:, 1]
    if policy["method"] == "entropy":
        return features[:, 2]
    standardized = (features - features.new_tensor(policy["mean"])) / features.new_tensor(policy["scale"])
    return standardized @ features.new_tensor(policy["weights"])


def fit_utilities(features, outcomes):
    mean = features.mean(0)
    scale = features.std(0).clamp_min(0.01)
    matrix = (features - mean) / scale
    penalty = torch.eye(matrix.shape[1]) * (0.03 * len(matrix))
    coeffs = torch.linalg.solve(matrix.T @ matrix + penalty, matrix.T @ (outcomes - outcomes.mean()))
    return {"method": "gain", "mean": mean.tolist(), "scale": scale.tolist(), "weights": coeffs.tolist()}


def collect(args, ids, original, mirror, single, double, use):
    features, before, after = [], [], []
    for section, values, _ in cache_pairs(args, ids, original, mirror):
        mask = use[section]
        logits = torch.from_numpy(values[mask])
        primary = decide(logits[:, single["heads"]], single)
        secondary = decide(logits[:, double["heads"]], double)
        features.append(routing_features(primary, logits[:, :6]))
        before.append(primary.topk(5, dim=1).indices.numpy())
        after.append(secondary.topk(5, dim=1).indices.numpy())
    return torch.cat(features), np.concatenate(before), np.concatenate(after)


def fit(features, before, after, truth, train):
    outcomes = (after[:, 0] == truth).astype(np.float32) - (before[:, 0] == truth).astype(np.float32)
    policies = [{"method": "margin"}, {"method": "entropy"},
                fit_utilities(features[train], torch.from_numpy(outcomes[train]))]
    trials, winners = [], {}
    for rate in (0.25, 0.50):
        choices = []
        for policy in policies:
            risk = policy_score(features, policy)
            threshold = torch.quantile(risk[train], 1 - rate).item()
            chosen = risk.numpy() >= threshold
            mixed = np.where(chosen[:, None], after, before)
            entry = {**policy, "name": f"{int(rate * 100)}_{policy['method']}", "target": rate,
                     "threshold": threshold, "calibration": score(mixed[~train], truth[~train]),
                     "calibration_calls": float(chosen[~train].mean())}
            choices.append(entry)
            print(entry["name"], entry["calibration"], entry["calibration_calls"], flush=True)
        trials.extend(choices)
        feasible = [entry for entry in choices if entry["calibration_calls"] <= rate + 0.04]
        selected = max(feasible, key=lambda p: p["calibration"]["hits1"]) if feasible else min(
            choices, key=lambda p: p["calibration_calls"])
        winners[str(rate)] = selected["name"]
    return {"trials": trials, "winners": winners}


def evaluate(args, rows, truth, masks, features, before, after, locked):
    groups = group_masks(args, rows, masks)
    output = {}
    predictions = {}
    for policy in locked["trials"]:
        name = policy["name"]
        if name not in locked["winners"].values():
            continue
        chosen = policy_score(features, policy).numpy() >= policy["threshold"]
        mixed = np.where(chosen[:, None], after, before)
        predictions[name] = (chosen, mixed)
        output[name] = {}
        for group, mask in groups.items():
            actual, prediction = truth[mask], mixed[mask]
            output[name][group] = {"score": score(prediction, actual),
                                   "mirrored_images": int(chosen[mask].sum()),
                                   "mean_local_observations": 4 + 4 * float(chosen[mask].mean()),
                                   "mean_view_count": 1 + float(chosen[mask].mean()),
                                   "top1_vs_previous": paired_class_stats(before[mask, 0] == actual,
                                                                          prediction[:, 0] == actual, actual),
                                   "top5_vs_previous": paired_class_stats((before[mask] == actual[:, None]).any(1),
                                                                          (prediction == actual[:, None]).any(1),
                                                                          actual)}
        print(name, output[name]["all"], output[name]["unseen"], flush=True)
    path = args.out / "routes.csv.gz"
    staged = path.with_suffix(".staged")
    with gzip.open(staged, "wt", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["filename", "class_index",
                         *[field for name in predictions for field in (f"{name}_mirror", f"{name}_prediction")]])
        for i, row in enumerate(rows):
            writer.writerow([row["filename"], truth[i], *[v for gate, top in predictions.values()
                                                           for v in (int(gate[i]), top[i, 0])]])
    staged.replace(path)
    write_json(args.out / "metrics.json", {"scores": output, "locked_sha256": sha256(args.out / "frozen.json"),
                                          "routes_sha256": sha256(path)})


def predict_selective(model, images, single, double, policy):
    raw = forward(model, images, 4, images.device)
    original = torch.stack([raw["x_glance"][0], *raw["x_focus"], raw["outputs_reg_focus_net"]], 1)
    scores = decide(original, single)
    needs_view = policy_score(routing_features(scores, original), policy) >= policy["threshold"]
    if needs_view.any():
        images = images[needs_view].flip(-1)
        mirrored = forward(model, images, 4, images.device)
        second = torch.stack([mirrored["x_glance"][0], *mirrored["x_focus"], mirrored["outputs_reg_focus_net"]], 1)
        all_heads = torch.cat((original[needs_view], second), dim=1)
        scores[needs_view] = decide(all_heads[:, double["heads"]], double)
    return scores, needs_view


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("fit", "evaluate"), required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--mirror", type=Path, required=True)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--frontier", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    index = args.data / "validation-index.jsonl"
    rows = load_index(index)
    ids = np.asarray([row["validation_id"] for row in rows])
    labels = np.asarray([row["class_index"] for row in rows])
    seen = args.data / "full_seen.txt"
    masks = split_masks(rows, seen)
    source = read_json(args.frontier)
    single = current_plan(read_json(args.previous))
    double = next(plan for plan in source["grid"]["dual8"] if plan["name"] == source["winners"]["dual8"])
    if double["recipe"] not in ("probabilities", "confidence_gate"):
        raise ValueError("Selective inference requires comparable probability outputs")
    original = validate_cache(args.original, index, False, len(rows))
    mirror = validate_cache(args.mirror, index, True, len(rows))
    if original != source["provenance"]["original"] or mirror != source["provenance"]["mirror"]:
        raise ValueError("View caches differ from the frozen models")
    provenance = {"single": single, "double": double, "seen": sha256(seen), "frontier": sha256(args.frontier),
                  "previous": sha256(args.previous), "code": sha256(Path(__file__))}
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "frozen.json"
    if args.phase == "fit":
        if path.exists():
            raise FileExistsError("The routing policy is already frozen")
        use = masks["previously_used"]
        stats = collect(args, ids, original, mirror, single, double, use)
        locked = fit(*stats, labels[use], masks["fit"][use])
        write_json(path, {**locked, "provenance": provenance})
    else:
        locked = read_json(path)
        if locked["provenance"] != provenance:
            raise ValueError("Routing inputs changed after selection")
        stats = collect(args, ids, original, mirror, single, double, np.ones(len(rows), dtype=bool))
        evaluate(args, rows, labels, masks, *stats, locked)


if __name__ == "__main__":
    main()
