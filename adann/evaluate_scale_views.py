import argparse
import csv
import gzip
from pathlib import Path

import numpy as np
import torch

from collect_adaptive_readouts import HEADS
from evaluate_adaptive_readouts import read_json, read_shards, score, split_masks, write_json
from evaluate_full_second96 import load_index
from evaluate_learned_scale import paired_class_stats, sha256
from evaluate_rgb_scale import forward
from evaluate_view_fusion import candidates, current_plan, decide, group_masks, ranks, validate_cache


def combined_shards(paths, ids, configs):
    loaders = [read_shards(path, ids, config["shard_size"]) for path, config in zip(paths, configs, strict=True)]
    for views in zip(*loaders, strict=True):
        section = views[0][0]
        if any(view[0] != section for view in views):
            raise ValueError("ImageNet shards do not align across view sizes")
        yield section, np.concatenate([view[1] for view in views], axis=1), views[0][2]


def predict(model, view_inputs, scheme):
    heads = []
    for view, count in enumerate(scheme["steps"]):
        images = view_inputs[view]
        result = forward(model, images, count, images.device)
        heads.extend([result["x_glance"][0], *result["x_focus"], result["outputs_reg_focus_net"]])
    return decide(torch.stack(heads, dim=1), scheme)


def fit(rows, labels, masks, provenance):
    bank = []
    for section, logits, _ in rows:
        bank.append(logits[masks["previously_used"][section]])
    bank = torch.from_numpy(np.concatenate(bank))
    used = masks["previously_used"]
    train, validate = masks["fit"][used], masks["calibration"][used]
    train_labels, cal_labels = torch.from_numpy(labels[used][train]), labels[used][validate]
    training, calibration = bank[train], bank[validate]
    grid, winners = {}, {}
    for views in (3, 4):
        steps = (4,) * views
        methods, heads = candidates(training, train_labels, steps)
        recipes = []
        for name, parameters in methods.items():
            trial = {"name": f"wide{4 * views}_{name}", "steps": list(steps), "heads": heads,
                     "recipe": "hybrid_gate" if name.startswith("hybrid_") else name, "parameters": parameters}
            trial["calibration"] = score(ranks(calibration, trial), cal_labels)
            print(trial["name"], trial["calibration"], flush=True)
            recipes.append(trial)
        budget = str(4 * views)
        winners[budget] = max(recipes, key=lambda plan: plan["calibration"]["hits1"])["name"]
        grid[budget] = recipes
    return {"provenance": provenance, "grid": grid, "winners": winners}


def evaluate(args, inputs, rows, ids, labels, masks, locked):
    frozen8 = read_json(args.frontier)
    all_trials = [trial for family in frozen8["grid"].values() for trial in family]
    previous8 = next(trial for trial in all_trials if trial["name"] == frozen8["winners"]["dual8"])
    previous4 = current_plan(read_json(args.previous))
    schemes = {plan["name"]: plan for plan in (previous4, previous8)}
    for budget, trials in locked["grid"].items():
        for plan in trials:
            if plan["name"] == locked["winners"][budget] or plan["recipe"] == "terminal_mean":
                schemes[plan["name"]] = plan
    table = {"original_focus4": np.empty((len(rows), 5), dtype=np.int16),
             **{name: np.empty((len(rows), 5), dtype=np.int16) for name in schemes}}
    for section, logits, native in inputs:
        table["original_focus4"][section] = native[:, 4]
        for name, plan in schemes.items():
            table[name][section] = ranks(torch.from_numpy(logits), plan)
    groups = group_masks(args, rows, masks)
    summary = {}
    for name, values in table.items():
        summary[name] = {}
        for group, mask in groups.items():
            truth, top = labels[mask], values[mask]
            metrics = score(top, truth)
            for ref in ("original_focus4", "previous_fusion", previous8["name"]):
                if ref != name:
                    old = table[ref][mask]
                    metrics[f"top1_vs_{ref}"] = paired_class_stats(old[:, 0] == truth, top[:, 0] == truth, truth)
                    metrics[f"top5_vs_{ref}"] = paired_class_stats((old == truth[:, None]).any(1),
                                                                   (top == truth[:, None]).any(1), truth)
            summary[name][group] = metrics
        print(name, summary[name]["all"], summary[name]["unseen"], flush=True)
    path = args.out / "predictions.csv.gz"
    staged = path.with_suffix(".staged")
    with gzip.open(staged, "wt", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        split = np.where(masks["fit"], "fit", np.where(masks["calibration"], "calibration", "unseen"))
        writer.writerow(["validation_id", "filename", "class_index", "split",
                         *[f"{name}_rank{k}" for name in table for k in range(1, 6)]])
        for i, row in enumerate(rows):
            writer.writerow([ids[i], row["filename"], labels[i], split[i],
                             *[label for predictions in table.values() for label in predictions[i]]])
    staged.replace(path)
    budgets = {name: {"steps": plan["steps"], "local_observations": sum(plan["steps"]),
                      "glance_calls": len(plan["steps"]), "global160_calls": len(plan["steps"])}
               for name, plan in schemes.items()}
    write_json(args.out / "metrics.json", {"provenance": locked["provenance"], "budgets": budgets,
                                          "frozen_sha256": sha256(args.out / "frozen.json"),
                                          "predictions_sha256": sha256(path), "scores": summary})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("fit", "evaluate"), required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--caches", type=Path, nargs=4, required=True)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--frontier", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    index = args.data / "validation-index.jsonl"
    seen = args.data / "full_seen.txt"
    rows = load_index(index)
    labels = np.asarray([row["class_index"] for row in rows], dtype=np.int64)
    ids = np.asarray([row["validation_id"] for row in rows], dtype=np.int32)
    masks = split_masks(rows, seen)
    configs = [validate_cache(path, index, bool(i % 2), len(rows)) for i, path in enumerate(args.caches)]
    if [config.get("resize_shorter", 311) for config in configs] != [311, 311, 288, 288]:
        raise ValueError("The first pair must use the original crop and the second pair the wider crop")
    equivalent = [{k: v for k, v in config.items() if k not in ("flip", "resize_shorter")} for config in configs]
    if any(config != equivalent[0] for config in equivalent) or any(config["heads"] != list(HEADS) for config in configs):
        raise ValueError("Views use different checkpoint or runtime configurations")
    provenance = {"views": configs, "seen_sha256": sha256(seen), "code_sha256": sha256(Path(__file__)),
                  "frontier_sha256": sha256(args.frontier), "previous_sha256": sha256(args.previous),
                  "view_fusion_sha256": sha256(Path(__file__).with_name("evaluate_view_fusion.py"))}
    args.out.mkdir(parents=True, exist_ok=True)
    output = args.out / "frozen.json"
    inputs = combined_shards(args.caches, ids, configs)
    if args.phase == "fit":
        if output.exists():
            raise FileExistsError("Scale-view selection is already frozen")
        write_json(output, fit(inputs, labels, masks, provenance))
    else:
        locked = read_json(output)
        if locked["provenance"] != provenance:
            raise ValueError("Scale-view evaluation inputs changed after selection")
        evaluate(args, inputs, rows, ids, labels, masks, locked)


if __name__ == "__main__":
    main()
