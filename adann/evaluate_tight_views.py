import argparse
import csv
import gzip
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import cross_entropy

from evaluate_adaptive_readouts import optimize, read_json, score, split_masks, write_json
from evaluate_full_second96 import load_index
from evaluate_learned_scale import paired_class_stats, sha256
from evaluate_rgb_scale import forward
from evaluate_scale_views import combined_shards
from evaluate_view_fusion import current_plan, decide, group_masks, validate_cache


FAMILIES = {
    "same16": ((0, 1, 2, 3),),
    "tight16": ((0, 1, 4, 5), (2, 3, 4, 5)),
    "view20": ((0, 1, 2, 3, 4),),
    "view24": ((0, 1, 2, 3, 4, 5),),
}
INPUT_SIZES = (311, 311, 288, 288, 352, 352)


def views_to_probabilities(raw, single):
    count = raw.shape[1] // 6
    pairs = [decide(raw[:, 6 * i:6 * (i + 1)], single) for i in range(count)]
    return torch.stack(pairs, dim=1)


def scale_probabilities(views, selected):
    scales = sorted({view // 2 for view in selected})
    return torch.stack([views[:, [i for i in selected if i // 2 == scale]].mean(1) for scale in scales], 1)


def gate_features(probs):
    best, predicted = probs.topk(2, dim=-1)
    mean_probs = probs.mean(1, keepdim=True)
    logs = probs.clamp_min(1e-12).log()
    entropy = -(probs * logs).sum(-1)
    disagreement = (probs * (logs - mean_probs.clamp_min(1e-12).log())).sum(-1)
    matches = (predicted[:, :, 0] == mean_probs.argmax(2)).float()
    return torch.stack((best[:, :, 0], best[:, :, 0] - best[:, :, 1], entropy, disagreement, matches), -1).flatten(1)


def train_pool(probs, labels):
    params = {"mean_scale": {}, "rank_pool": {}}
    count = probs.shape[1]
    for power in (0.5, 1.0, 2.0):
        transformed = probs.clamp_min(1e-12).pow(power)

        def power_loss(parameter):
            pooled = torch.einsum("nsc,s->nc", transformed, parameter.softmax(0))
            return cross_entropy(pooled.clamp_min(1e-12).log() / power, labels) + 0.003 * parameter.square().mean()

        fitted = optimize(torch.zeros(count, requires_grad=True), power_loss)
        params[f"power_{power:g}"] = {"power": power, "weights": fitted.softmax(0).tolist()}
    features = gate_features(probs)
    mean, scale = features.mean(0), features.std(0).clamp_min(0.02)
    design = (features - mean) / scale
    bias = torch.tensor(params["power_1"]["weights"]).log()
    truth = probs.gather(2, labels[:, None, None].expand(-1, count, 1)).squeeze(2)

    def gate_loss(parameter):
        weights = (design @ parameter + bias).softmax(1)
        return -(weights * truth).sum(1).clamp_min(1e-12).log().mean() + 0.05 * parameter.square().sum()

    gate = optimize(torch.zeros(design.shape[1], count, requires_grad=True), gate_loss)
    params["scale_gate"] = {"gate": gate.tolist(), "bias": bias.tolist(), "mean": mean.tolist(),
                            "scale": scale.tolist()}
    return params


def decisions(raw, views, incumbent, plan):
    if plan["method"] == "incumbent":
        return incumbent
    used, params = plan["views"], plan["parameters"]
    if plan["method"] == "mean_terminal":
        return raw[:, [6 * view + 4 for view in used]].float().mean(1)
    if plan["method"] == "incumbent_plus_tight":
        tight = views[:, [view for view in used if view >= 4]].mean(1)
        return (1 - params["alpha"]) * incumbent.softmax(1) + params["alpha"] * tight
    probs = scale_probabilities(views, used)
    if plan["method"] == "mean_scale":
        return probs.mean(1)
    if plan["method"] == "rank_pool":
        positions = probs.topk(50, dim=2).indices
        scores = probs.new_tensor([1 / (10 + k) for k in range(1, 51)])
        return torch.zeros_like(probs).scatter_(2, positions, scores.expand_as(positions)).sum(1)
    if plan["method"] == "scale_gate":
        features = (gate_features(probs) - probs.new_tensor(params["mean"])) / probs.new_tensor(params["scale"])
        weights = (features @ probs.new_tensor(params["gate"]) + probs.new_tensor(params["bias"])).softmax(1)
        return torch.einsum("nsc,ns->nc", probs, weights)
    if plan["method"].startswith("power_"):
        return torch.einsum("nsc,s->nc", probs.clamp_min(1e-12).pow(params["power"]),
                            probs.new_tensor(params["weights"]))
    raise ValueError(f"Unknown scale fusion method {plan['method']}")


def predict(model, source_views, single, prior, plan):
    pieces = {}
    for index in plan["views"]:
        images = source_views[index]
        output = forward(model, images, 4, images.device)
        pieces[index] = torch.stack([output["x_glance"][0], *output["x_focus"], output["outputs_reg_focus_net"]], 1)
    placeholder = torch.zeros_like(next(iter(pieces.values())))
    raw = torch.cat([pieces.get(i, placeholder) for i in range(len(INPUT_SIZES))], dim=1)
    views = views_to_probabilities(raw, single)
    incumbent = decide(raw[:, prior["heads"]], prior) if plan["method"].startswith("incumbent") else None
    return decisions(raw, views, incumbent, plan)


def previous_scheme(path):
    frozen = read_json(path)
    return next(trial for trial in frozen["grid"]["16"] if trial["name"] == frozen["winners"]["16"])


def fit(inputs, labels, masks, single, prior, provenance):
    used = masks["previously_used"]
    train, cal = masks["fit"][used], masks["calibration"][used]
    selected_views, selected_raw = [], []
    for section, raw, _ in inputs:
        selected = torch.from_numpy(raw[used[section]])
        selected_raw.append(selected[:, 4::6])
        selected_views.append((views_to_probabilities(selected, single), decide(selected[:, prior["heads"]], prior)))
    pool = torch.cat([views for views, _ in selected_views])
    old = torch.cat([incumbent for _, incumbent in selected_views])
    terminal = torch.cat(selected_raw)
    truth = torch.from_numpy(labels[used][train])
    answers = labels[used][cal]
    grid, winners = {}, {}
    for family, combinations in FAMILIES.items():
        trials = []
        for used_views in combinations:
            parameters = train_pool(scale_probabilities(pool[train], used_views), truth)
            parameters["mean_terminal"] = {}
            if family in ("view20", "view24"):
                for alpha in (0.12, 0.25, 0.4):
                    parameters[f"incumbent_{alpha}"] = {"alpha": alpha}
            for name, knobs in parameters.items():
                plan = {"name": f"{family}_{''.join(map(str, used_views))}_{name}",
                        "views": list(used_views), "parameters": knobs,
                        "method": "incumbent_plus_tight" if name.startswith("incumbent_") else name}
                if name == "mean_terminal":
                    predictions = terminal[cal][:, list(used_views)].mean(1)
                else:
                    predictions = decisions(None, pool[cal], old[cal], plan)
                plan["calibration"] = score(predictions.topk(5, dim=1).indices.numpy(), answers)
                trials.append(plan)
                print(plan["name"], plan["calibration"]["hits1"], plan["calibration"]["hits5"], flush=True)
        grid[family] = trials
        winners[family] = max(trials, key=lambda plan: plan["calibration"]["hits1"])["name"]
        print("LOCK", family, winners[family], flush=True)
    return {"provenance": provenance, "grid": grid, "winners": winners,
            "incumbent_calibration": score(old[cal].topk(5, dim=1).indices.numpy(), answers)}


def evaluate(args, inputs, rows, ids, labels, masks, single, prior, locked):
    plans = {"incumbent16": {"views": [0, 1, 2, 3], "method": "incumbent", "parameters": {}}}
    for family, trials in locked["grid"].items():
        winner = next(trial for trial in trials if trial["name"] == locked["winners"][family])
        plans[winner["name"]] = winner
        control = next(trial for trial in trials if trial["views"] == winner["views"] and trial["method"] == "mean_terminal")
        plans[control["name"]] = control
    output = {"original_focus4": np.empty((len(rows), 5), dtype=np.int16),
              **{name: np.empty((len(rows), 5), dtype=np.int16) for name in plans}}
    for section, raw, native in inputs:
        output["original_focus4"][section] = native[:, 4]
        logits = torch.from_numpy(raw)
        probs = views_to_probabilities(logits, single)
        old = decide(logits[:, prior["heads"]], prior)
        for name, plan in plans.items():
            result = decisions(logits, probs, old, plan)
            output[name][section] = result.topk(5, dim=1).indices.numpy()
    subsets = group_masks(args, rows, masks)
    results = {}
    for name, top in output.items():
        results[name] = {}
        for subset, mask in subsets.items():
            truth, predictions = labels[mask], top[mask]
            stats = score(predictions, truth)
            for ref in ("original_focus4", "incumbent16"):
                if ref != name:
                    past = output[ref][mask]
                    stats[f"top1_vs_{ref}"] = paired_class_stats(past[:, 0] == truth, predictions[:, 0] == truth, truth)
                    stats[f"top5_vs_{ref}"] = paired_class_stats((past == truth[:, None]).any(1),
                                                               (predictions == truth[:, None]).any(1), truth)
            results[name][subset] = stats
        print("RESULT", name, results[name]["all"]["top1"], results[name]["all"]["top5"],
              results[name]["unseen"]["top1"], flush=True)
    path = args.out / "predictions.csv.gz"
    staged = path.with_suffix(".staged")
    with gzip.open(staged, "wt", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["validation_id", "filename", "class_index", "split",
                         *[f"{name}_rank{k}" for name in output for k in range(1, 6)]])
        split = np.where(masks["fit"], "fit", np.where(masks["calibration"], "calibration", "unseen"))
        for i, row in enumerate(rows):
            writer.writerow([ids[i], row["filename"], labels[i], split[i],
                             *[value for top in output.values() for value in top[i]]])
    staged.replace(path)
    budgets = {name: {"views": plan["views"], "short_edges": [INPUT_SIZES[i] for i in plan["views"]],
                      "local_observations": 4 * len(plan["views"]), "full_forwards": len(plan["views"])}
               for name, plan in plans.items()}
    write_json(args.out / "metrics.json", {"provenance": locked["provenance"], "scores": results,
                                          "budgets": budgets, "frozen_sha256": sha256(args.out / "frozen.json"),
                                          "predictions_sha256": sha256(path)})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("fit", "evaluate"), required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--caches", type=Path, nargs=6, required=True)
    parser.add_argument("--single", type=Path, required=True)
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    index = args.data / "validation-index.jsonl"
    seen = args.data / "full_seen.txt"
    rows = load_index(index)
    ids = np.asarray([row["validation_id"] for row in rows], dtype=np.int32)
    labels = np.asarray([row["class_index"] for row in rows], dtype=np.int64)
    masks = split_masks(rows, seen)
    configs = [validate_cache(path, index, bool(i % 2), len(rows)) for i, path in enumerate(args.caches)]
    if tuple(config.get("resize_shorter", 311) for config in configs) != INPUT_SIZES:
        raise ValueError("Incorrect view sizes or cache order")
    common = [{k: v for k, v in config.items() if k not in ("flip", "resize_shorter")} for config in configs]
    if any(config != common[0] for config in common):
        raise ValueError("Views use inconsistent forward settings")
    single, prior = current_plan(read_json(args.single)), previous_scheme(args.prior)
    provenance = {"views": configs, "seen_sha256": sha256(seen), "code_sha256": sha256(Path(__file__)),
                  "prior_sha256": sha256(args.prior), "single_sha256": sha256(args.single)}
    args.out.mkdir(parents=True, exist_ok=True)
    frozen = args.out / "frozen.json"
    inputs = combined_shards(args.caches, ids, configs)
    if args.phase == "fit":
        if frozen.exists():
            raise FileExistsError("Candidates are already frozen")
        write_json(frozen, fit(inputs, labels, masks, single, prior, provenance))
    else:
        locked = read_json(frozen)
        if locked["provenance"] != provenance:
            raise ValueError("Evaluation inputs changed since candidate selection")
        evaluate(args, inputs, rows, ids, labels, masks, single, prior, locked)


if __name__ == "__main__":
    main()
