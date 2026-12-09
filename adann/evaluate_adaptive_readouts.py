import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import cross_entropy

from collect_adaptive_readouts import HEADS
from evaluate_full_second96 import load_index
from evaluate_learned_scale import paired_class_stats, sha256


FAMILIES = ("temporal", "with_global")
RECIPES = ("equal_logits", "learned_logits", "probabilities", "confidence_gate")
TEMPERATURES = (0.5, 0.65, 0.8, 1.0, 1.25, 1.5, 1.85, 2.25, 3.0)
SPLIT_SEED = 73


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, payload):
    staged = path.with_suffix(".staged")
    staged.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    staged.replace(path)


def read_shards(cache, ids, width):
    for start in range(0, len(ids), width):
        end = min(start + width, len(ids))
        shard = cache / f"shard-{start // width:03d}.npz"
        with np.load(shard, allow_pickle=False) as data:
            np.testing.assert_array_equal(data["ids"], ids[start:end])
            logits, native = data["logits"], data["top"]
        if logits.shape != (end - start, len(HEADS), 1000) or native.shape != (end - start, len(HEADS), 5):
            raise ValueError(f"Invalid readout shape in {shard}")
        if not np.isfinite(logits).all() or native.min() < 0 or native.max() >= 1000:
            raise ValueError(f"Invalid readout values in {shard}")
        native_scores = np.take_along_axis(logits, native, axis=2)
        if np.any(native_scores[:, :, 0] != logits.max(axis=2)) or np.any(np.diff(native_scores, axis=2) > 0):
            raise ValueError(f"Native ranks disagree with logits in {shard}")
        yield slice(start, end), logits, native


def split_masks(rows, seen_file):
    names = [row["filename"] for row in rows]
    seen_names = set(seen_file.read_text(encoding="utf-8-sig").splitlines())
    if len(seen_names) != 7791 or not seen_names.issubset(names):
        raise ValueError("Expected the 7,791 previously used images")
    classes = np.asarray([row["class_index"] for row in rows])
    seen = np.isin(names, sorted(seen_names))
    listed = np.random.default_rng(SPLIT_SEED).permutation(np.unique(classes[seen]))
    fit_classes = listed[:int(0.7 * len(listed))]
    fit = seen & np.isin(classes, fit_classes)
    return {"fit": fit, "calibration": seen & ~fit, "previously_used": seen, "unseen": ~seen}


def optimize(parameter, loss):
    optimizer = torch.optim.LBFGS([parameter], max_iter=30, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        value = loss(parameter)
        value.backward()
        return value

    optimizer.step(closure)
    return parameter.detach()


def probability_features(probs, terminal):
    best, indices = probs.topk(2, dim=-1)
    entropy = -(probs * probs.clamp_min(1e-12).log()).sum(-1)
    agrees = (indices[:, :, 0] == indices[:, terminal:terminal + 1, 0]).float()
    return torch.stack((best[:, :, 0], best[:, :, 0] - best[:, :, 1], entropy, agrees), 2).flatten(1)


def fit_recipes(logits, labels, heads, budget):
    count = len(heads)
    temperatures = torch.tensor([
        min(TEMPERATURES, key=lambda t: cross_entropy(logits[:, head] / t, labels).item())
        for head in range(count)
    ])

    def logit_loss(parameter):
        weights = parameter[:-1].softmax(0)
        scores = torch.einsum("nhc,h->nc", logits, weights) * parameter[-1].exp()
        return cross_entropy(scores, labels) + 0.001 * parameter.square().mean()

    linear = optimize(torch.zeros(count + 1, requires_grad=True), logit_loss)
    true_logits = logits.gather(2, labels[:, None, None].expand(-1, count, 1)).squeeze(2)
    scaled = logits / temperatures[None, :, None]
    truth = (true_logits / temperatures - scaled.logsumexp(2)).exp()
    mixture = optimize(torch.zeros(count, requires_grad=True),
                       lambda p: -(truth @ p.softmax(0)).clamp_min(1e-12).log().mean() +
                       0.001 * p.square().mean())
    features = probability_features(scaled.softmax(2), heads.index(budget))
    mean = features.mean(0)
    scale = features.std(0).clamp_min(0.02)
    features = (features - mean) / scale

    def gate_loss(parameter):
        weights = (features @ parameter + mixture).softmax(1)
        return -(truth * weights).sum(1).clamp_min(1e-12).log().mean() + 0.025 * parameter.square().sum()

    gate = optimize(torch.zeros(features.shape[1], count, requires_grad=True), gate_loss)
    return {
        "equal_logits": {"weights": [1 / count] * count},
        "learned_logits": {"weights": linear[:-1].softmax(0).tolist(),
                           "fit_scale": linear[-1].exp().item()},
        "probabilities": {"weights": mixture.softmax(0).tolist(), "temperatures": temperatures.tolist()},
        "confidence_gate": {"bias": mixture.tolist(), "temperatures": temperatures.tolist(),
                            "mean": mean.tolist(), "scale": scale.tolist(), "gate": gate.tolist()},
    }


def fuse(logits, scheme):
    heads = scheme["heads"]
    parameters = scheme["parameters"]
    selected = logits[:, heads].float()
    strategy = scheme["recipe"]
    if strategy in ("equal_logits", "learned_logits"):
        return torch.einsum("nhc,h->nc", selected, selected.new_tensor(parameters["weights"]))
    temperatures = selected.new_tensor(parameters["temperatures"])
    probs = (selected / temperatures[None, :, None]).softmax(2)
    if strategy == "probabilities":
        return torch.einsum("nhc,h->nc", probs, selected.new_tensor(parameters["weights"]))
    if strategy != "confidence_gate":
        raise ValueError(f"Unknown fusion recipe {strategy}")
    features = probability_features(probs, heads.index(scheme["budget"]))
    features = (features - selected.new_tensor(parameters["mean"])) / selected.new_tensor(parameters["scale"])
    weights = (features @ selected.new_tensor(parameters["gate"]) + selected.new_tensor(parameters["bias"])).softmax(1)
    return torch.einsum("nhc,nh->nc", probs, weights)


def top5(logits, scheme):
    return fuse(logits, scheme).topk(5, dim=1).indices.numpy()


def score(top, labels):
    hits1 = int((top[:, 0] == labels).sum())
    hits5 = int((top == labels[:, None]).any(axis=1).sum())
    return {"n": len(labels), "hits1": hits1, "hits5": hits5,
            "top1": 100 * hits1 / len(labels), "top5": 100 * hits5 / len(labels)}


def fit(args, ids, labels, masks, config, provenance):
    used_logits, used_top = [], []
    for section, logits, native in read_shards(args.cache, ids, config["shard_size"]):
        mask = masks["previously_used"][section]
        used_logits.append(logits[mask])
        used_top.append(native[mask])
    used = masks["previously_used"]
    logits = torch.from_numpy(np.concatenate(used_logits))
    native = np.concatenate(used_top)
    is_fit = masks["fit"][used]
    is_cal = masks["calibration"][used]
    fit_labels = torch.from_numpy(labels[used][is_fit])
    cal_labels = labels[used][is_cal]
    fit_logits, cal_logits = logits[is_fit], logits[is_cal]
    plans, baseline, shortlisted = [], {}, []
    for budget in (2, 4):
        baseline[str(budget)] = score(native[is_cal, budget], cal_labels)
        for family in FAMILIES:
            heads = list(range(budget + 1))
            if family == "with_global":
                heads.append(5)
            recipes = fit_recipes(fit_logits[:, heads].contiguous(), fit_labels, heads, budget)
            trials = []
            for recipe in RECIPES:
                scheme = {"name": f"{budget}_{family}_{recipe}", "budget": budget, "family": family,
                          "heads": heads, "recipe": recipe, "parameters": recipes[recipe]}
                scheme["calibration"] = score(top5(cal_logits, scheme), cal_labels)
                trials.append(scheme)
                print(scheme["name"], scheme["calibration"], flush=True)
            plans.extend(trials)
            shortlisted.append(max(trials, key=lambda plan: plan["calibration"]["hits1"])["name"])
    locked = {"provenance": provenance, "split_seed": SPLIT_SEED,
              "counts": {name: int(mask.sum()) for name, mask in masks.items()},
              "calibration_baseline": baseline, "trials": plans, "shortlist": shortlisted}
    write_json(args.out / "frozen.json", locked)


def evaluate(args, rows, ids, labels, masks, config, provenance):
    locked_path = args.out / "frozen.json"
    locked = read_json(locked_path)
    if locked["provenance"] != provenance or locked["split_seed"] != SPLIT_SEED:
        raise ValueError("Evaluation data or implementation differs from frozen setup")
    candidates = {trial["name"]: trial for trial in locked["trials"] if trial["name"] in locked["shortlist"]}
    baseline = {budget: np.empty((len(rows), 5), dtype=np.int16) for budget in (2, 4)}
    predictions = {name: np.empty((len(rows), 5), dtype=np.int16) for name in candidates}
    for section, logits, native in read_shards(args.cache, ids, config["shard_size"]):
        for budget in baseline:
            baseline[budget][section] = native[:, budget]
        for name, plan in candidates.items():
            predictions[name][section] = top5(torch.from_numpy(logits), plan)
    groups = {}
    if args.manifest:
        with args.manifest.open(encoding="utf-8-sig", newline="") as stream:
            groups = {row["filename"]: row["group"] for row in csv.DictReader(stream)}
    group = np.asarray([groups.get(row["filename"], "") for row in rows])
    masks = {"all": np.ones(len(rows), dtype=bool), **masks}
    for name in ("small", "large"):
        if (group == name).any():
            masks[f"project_{name}"] = group == name
    results = {"frozen_sha256": sha256(locked_path), "provenance": provenance, "baselines": {}, "candidates": {}}
    for budget, top in baseline.items():
        results["baselines"][str(budget)] = {name: score(top[mask], labels[mask]) for name, mask in masks.items()}
    for name, plan in candidates.items():
        top = predictions[name]
        ref = baseline[plan["budget"]]
        metrics = {}
        for subset, mask in masks.items():
            truth = labels[mask]
            stats = score(top[mask], truth)
            stats["paired_top1"] = paired_class_stats(ref[mask, 0] == truth, top[mask, 0] == truth, truth)
            stats["paired_top5"] = paired_class_stats((ref[mask] == truth[:, None]).any(axis=1),
                                                     (top[mask] == truth[:, None]).any(axis=1), truth)
            metrics[subset] = stats
        results["candidates"][name] = metrics
        print(name, metrics["all"], metrics["unseen"], flush=True)
    output = args.out / "predictions.csv.gz"
    staged = output.with_suffix(".staged")
    columns = {"baseline2": baseline[2], "baseline4": baseline[4], **predictions}
    with gzip.open(staged, "wt", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["validation_id", "filename", "class_index", "split", "project_group",
                         *[f"{name}_rank{rank}" for name in columns for rank in range(1, 6)]])
        for i, row in enumerate(rows):
            split = "fit" if masks["fit"][i] else "calibration" if masks["calibration"][i] else "unseen"
            writer.writerow([ids[i], row["filename"], labels[i], split, group[i],
                             *[class_id for matrix in columns.values() for class_id in matrix[i]]])
    staged.replace(output)
    results["predictions_sha256"] = sha256(output)
    write_json(args.out / "metrics.json", results)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("fit", "evaluate"), required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    index_path = args.data / "validation-index.jsonl"
    seen_path = args.data / "full_seen.txt"
    rows = load_index(index_path)
    ids = np.asarray([row["validation_id"] for row in rows], dtype=np.int32)
    labels = np.asarray([row["class_index"] for row in rows], dtype=np.int64)
    config = read_json(args.cache / "config.json")
    complete = read_json(args.cache / "complete.json")
    if config["heads"] != list(HEADS) or config["flip"] or complete["n"] != len(rows):
        raise ValueError("Expected the complete original-view AdaptiveNN readouts")
    if config["dataset_index_sha256"] != sha256(index_path):
        raise ValueError("Readouts use a different ImageNet index")
    provenance = {"readouts": config, "used_sha256": sha256(seen_path),
                  "evaluator_sha256": sha256(Path(__file__))}
    masks = split_masks(rows, seen_path)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.phase == "fit":
        if (args.out / "frozen.json").exists():
            raise FileExistsError("Candidate shortlist is already frozen")
        fit(args, ids, labels, masks, config, provenance)
    else:
        evaluate(args, rows, ids, labels, masks, config, provenance)


if __name__ == "__main__":
    main()
