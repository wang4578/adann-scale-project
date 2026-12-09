import argparse
import csv
import gzip
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import cross_entropy

from collect_adaptive_readouts import HEADS
from evaluate_adaptive_readouts import (
    fit_recipes,
    fuse,
    optimize,
    probability_features,
    read_json,
    read_shards,
    score,
    split_masks,
    write_json,
)
from evaluate_full_second96 import load_index
from evaluate_learned_scale import paired_class_stats, sha256
from evaluate_rgb_scale import forward


SCHEDULES = {
    "single4": ((4,),),
    "dual4": ((2, 2), (3, 1), (1, 3)),
    "dual6": ((3, 3),),
    "dual8": ((4, 4),),
}


def head_indices(steps):
    width = len(HEADS)
    return [view * width + head for view, count in enumerate(steps) for head in (*range(count + 1), width - 1)]


def current_plan(frozen):
    prior = next(trial for trial in frozen["trials"] if trial["name"] == "4_with_global_confidence_gate")
    return {"name": "previous_fusion", "steps": [4], "heads": prior["heads"],
            "recipe": prior["recipe"], "parameters": prior["parameters"]}


def standardized(logits):
    return (logits - logits.mean(2, keepdim=True)) / logits.std(2, keepdim=True).clamp_min(0.01)


def fit_normalized(logits, labels, terminal, temperatures):
    normalized = standardized(logits)
    probs = (logits / torch.tensor(temperatures)[None, :, None]).softmax(2)
    features = probability_features(probs, terminal)
    mean = features.mean(0)
    scale = features.std(0).clamp_min(0.02)
    features = (features - mean) / scale
    count = logits.shape[1]

    def linear_loss(parameters):
        weights = parameters[:-1].softmax(0)
        pooled = torch.einsum("nhc,h->nc", normalized, weights)
        return cross_entropy(pooled * parameters[-1].exp(), labels) + 0.001 * parameters.square().mean()

    coeffs = torch.zeros(count + 1)
    coeffs[-1] = 2.0
    linear = optimize(coeffs.requires_grad_(), linear_loss)

    def gate_loss(gate):
        weights = (features @ gate + linear[:-1]).softmax(1)
        pooled = torch.einsum("nhc,nh->nc", normalized, weights)
        return cross_entropy(pooled * linear[-1].exp(), labels) + 0.06 * gate.square().sum()

    gate = optimize(torch.zeros(features.shape[1], count, requires_grad=True), gate_loss)
    return {
        "normalized_logits": {"weights": linear[:-1].softmax(0).tolist()},
        "normalized_gate": {"bias": linear[:-1].tolist(), "temperatures": temperatures,
                            "fit_scale": linear[-1].exp().item(),
                            "mean": mean.tolist(), "scale": scale.tolist(), "gate": gate.tolist()},
    }


def terminal_positions(steps):
    return [sum(count + 2 for count in steps[:view]) + steps[view] for view in range(len(steps))]


def decide(selected, trial):
    recipe = trial["recipe"]
    params = trial["parameters"]
    selected = selected.float()
    if recipe == "terminal_mean":
        return selected[:, terminal_positions(trial["steps"])].mean(1)
    if recipe == "normalized_logits":
        return torch.einsum("nhc,h->nc", standardized(selected), selected.new_tensor(params["weights"]))
    if recipe == "normalized_gate":
        probs = (selected / selected.new_tensor(params["temperatures"])[None, :, None]).softmax(2)
        features = probability_features(probs, trial["steps"][0])
        features = (features - selected.new_tensor(params["mean"])) / selected.new_tensor(params["scale"])
        weights = (features @ selected.new_tensor(params["gate"]) + selected.new_tensor(params["bias"])).softmax(1)
        return torch.einsum("nhc,nh->nc", standardized(selected), weights) * params["fit_scale"]
    if recipe == "hybrid_gate":
        base = {**trial, "recipe": "confidence_gate", "parameters": params["probability"]}
        alternative = {**trial, "recipe": "normalized_gate", "parameters": params["logit"]}
        log_prob = decide(selected, base).clamp_min(1e-12).log()
        normalized_score = decide(selected, alternative).log_softmax(1)
        return (1 - params["ratio"]) * log_prob + params["ratio"] * normalized_score
    dense = {"heads": list(range(selected.shape[1])), "budget": trial["steps"][0],
             "recipe": recipe, "parameters": params}
    return fuse(selected, dense)


def predict(model, images, trial):
    observed = []
    for view, count in enumerate(trial["steps"]):
        source = images if view == 0 else images.flip(-1)
        result = forward(model, source, count, images.device)
        observed.extend([result["x_glance"][0], *result["x_focus"], result["outputs_reg_focus_net"]])
    return decide(torch.stack(observed, dim=1), trial)


def cache_pairs(args, ids, original, mirror):
    width = original["shard_size"]
    if mirror["shard_size"] != width:
        raise ValueError("The original and mirror shards must align")
    left = read_shards(args.original, ids, width)
    right = read_shards(args.mirror, ids, width)
    for (section, base, native), (same_section, flipped, _) in zip(left, right, strict=True):
        if section != same_section:
            raise ValueError("The view shards disagree")
        yield section, np.concatenate((base, flipped), 1), native


def candidates(logits, labels, steps):
    heads = head_indices(steps)
    chosen = logits[:, heads].contiguous()
    previous_recipes = fit_recipes(chosen, labels, heads, steps[0])
    temperatures = previous_recipes["probabilities"]["temperatures"]
    normalized = fit_normalized(chosen, labels, steps[0], temperatures)
    recipes = {"terminal_mean": {}, **previous_recipes, **normalized}
    for ratio in (0.2, 0.5):
        recipes[f"hybrid_{ratio:.1f}"] = {"ratio": ratio, "probability": recipes["confidence_gate"],
                                         "logit": recipes["normalized_gate"]}
    return recipes, heads


def ranks(logits, trial):
    return decide(logits[:, trial["heads"]], trial).topk(5, dim=1).indices.numpy()


def fit(args, ids, labels, masks, original, mirror, provenance):
    data = []
    for section, logits, _ in cache_pairs(args, ids, original, mirror):
        data.append(logits[masks["previously_used"][section]])
    logits = torch.from_numpy(np.concatenate(data))
    used = masks["previously_used"]
    train = masks["fit"][used]
    cal = masks["calibration"][used]
    fit_data, cal_data = logits[train], logits[cal]
    fit_labels, cal_labels = torch.from_numpy(labels[used][train]), labels[used][cal]
    incumbent = current_plan(read_json(args.previous))
    incumbent["calibration"] = score(ranks(cal_data, incumbent), cal_labels)
    grid, winners = {"single4": [incumbent]}, {}
    for family, schedules in SCHEDULES.items():
        group = grid.setdefault(family, [])
        for steps in schedules:
            recipes, heads = candidates(fit_data, fit_labels, steps)
            for name, parameters in recipes.items():
                plan = {"name": f"{family}_{''.join(map(str, steps))}_{name}",
                        "steps": list(steps), "heads": heads, "parameters": parameters,
                        "recipe": "hybrid_gate" if name.startswith("hybrid_") else name}
                plan["calibration"] = score(ranks(cal_data, plan), cal_labels)
                print(plan["name"], plan["calibration"]["hits1"], plan["calibration"]["hits5"], flush=True)
                group.append(plan)
        winners[family] = max(group, key=lambda item: item["calibration"]["hits1"])["name"]
        print(f"LOCK {family} {winners[family]}", flush=True)
    write_json(args.out / "frozen.json", {"provenance": provenance, "grid": grid, "winners": winners})


def group_masks(args, rows, masks):
    result = {"all": np.ones(len(rows), dtype=bool), **masks}
    if args.manifest:
        with args.manifest.open(encoding="utf-8-sig", newline="") as stream:
            size = {row["filename"]: row["group"] for row in csv.DictReader(stream)}
        for group in ("small", "large"):
            result[f"project_{group}"] = np.asarray([size.get(row["filename"]) == group for row in rows])
    return result


def evaluate(args, rows, ids, labels, masks, original, mirror, provenance):
    frozen_path = args.out / "frozen.json"
    frozen = read_json(frozen_path)
    if provenance != frozen["provenance"]:
        raise ValueError("Inputs have changed since candidate selection")
    previous = current_plan(read_json(args.previous))
    selected = {"previous_fusion": previous}
    for family, trials in frozen["grid"].items():
        winner = next(trial for trial in trials if trial["name"] == frozen["winners"][family])
        selected[winner["name"]] = winner
        if len(winner["steps"]) == 2 and winner["recipe"] != "terminal_mean":
            control = next(trial for trial in trials if trial["steps"] == winner["steps"]
                           and trial["recipe"] == "terminal_mean")
            selected[control["name"]] = control
    output = {"original_focus4": np.empty((len(rows), 5), dtype=np.int16),
              **{name: np.empty((len(rows), 5), dtype=np.int16) for name in selected}}
    for section, logits, native in cache_pairs(args, ids, original, mirror):
        output["original_focus4"][section] = native[:, 4]
        for name, trial in selected.items():
            output[name][section] = ranks(torch.from_numpy(logits), trial)
    subsets = group_masks(args, rows, masks)
    audit = {}
    for name, predictions in output.items():
        audit[name] = {}
        for subset, mask in subsets.items():
            truth = labels[mask]
            top = predictions[mask]
            entry = score(top, truth)
            for ref_name in ("original_focus4", "previous_fusion"):
                if name == ref_name:
                    continue
                ref = output[ref_name][mask]
                entry[f"top1_vs_{ref_name}"] = paired_class_stats(ref[:, 0] == truth, top[:, 0] == truth, truth)
                entry[f"top5_vs_{ref_name}"] = paired_class_stats((ref == truth[:, None]).any(1),
                                                                (top == truth[:, None]).any(1), truth)
            audit[name][subset] = entry
        print(name, audit[name]["all"], audit[name]["unseen"], flush=True)
    output_path = args.out / "predictions.csv.gz"
    staged = output_path.with_suffix(".staged")
    with gzip.open(staged, "wt", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["validation_id", "filename", "class_index", "split",
                         *[f"{name}_rank{k}" for name in output for k in range(1, 6)]])
        for i, row in enumerate(rows):
            split = "fit" if masks["fit"][i] else "calibration" if masks["calibration"][i] else "unseen"
            writer.writerow([ids[i], row["filename"], labels[i], split,
                             *[label for values in output.values() for label in values[i]]])
    staged.replace(output_path)
    budgets = {name: {"views": len(trial["steps"]), "local_observations": sum(trial["steps"]),
                      "glance_calls": len(trial["steps"]), "global160_calls": len(trial["steps"]),
                      "steps": trial["steps"], "readout_heads": trial["heads"]}
               for name, trial in selected.items()}
    write_json(args.out / "metrics.json", {"frozen_sha256": sha256(frozen_path), "provenance": provenance,
                                          "predictions_sha256": sha256(output_path), "budgets": budgets,
                                          "scores": audit})


def validate_cache(path, index, flip, count):
    config = read_json(path / "config.json")
    complete = read_json(path / "complete.json")
    if config["heads"] != list(HEADS) or config["flip"] != flip or complete["n"] != count:
        raise ValueError(f"Incomplete or invalid view at {path}")
    if config["dataset_index_sha256"] != sha256(index):
        raise ValueError(f"Readout classes or index changed for {path}")
    return config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("fit", "evaluate"), required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--mirror", type=Path, required=True)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    index = args.data / "validation-index.jsonl"
    rows = load_index(index)
    seen = args.data / "full_seen.txt"
    masks = split_masks(rows, seen)
    ids = np.asarray([row["validation_id"] for row in rows], dtype=np.int32)
    labels = np.asarray([row["class_index"] for row in rows], dtype=np.int64)
    original = validate_cache(args.original, index, False, len(rows))
    mirror = validate_cache(args.mirror, index, True, len(rows))
    if {k: v for k, v in original.items() if k != "flip"} != {k: v for k, v in mirror.items() if k != "flip"}:
        raise ValueError("Original and mirrored forward configurations differ")
    provenance = {"original": original, "mirror": mirror, "seen_sha256": sha256(seen),
                  "previous_sha256": sha256(args.previous), "code_sha256": sha256(Path(__file__)),
                  "readout_helpers_sha256": sha256(Path(__file__).with_name("evaluate_adaptive_readouts.py"))}
    args.out.mkdir(parents=True, exist_ok=True)
    if args.phase == "fit":
        if (args.out / "frozen.json").exists():
            raise FileExistsError("Model selection is already frozen")
        fit(args, ids, labels, masks, original, mirror, provenance)
    else:
        evaluate(args, rows, ids, labels, masks, original, mirror, provenance)


if __name__ == "__main__":
    main()
