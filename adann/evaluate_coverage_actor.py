import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import gzip
from pathlib import Path
import warnings

import numpy as np
import torch

from coverage_actor import CoverageDeiTS, OFFSETS, classification_readouts, pick_action
from evaluate_adaptive_readouts import read_json, score, split_masks, write_json
from evaluate_full_second96 import load_index
from evaluate_learned_scale import build_batches, paired_class_stats, sha256
from evaluate_rgb_scale import MODEL_CONFIG, forward
from evaluate_view_fusion import group_masks
from models.dynamic_deitS import dynamic_deitS


METHODS = ("no_coverage", "with_coverage")
RATES = (0.10, 0.25, 0.50, 0.75, 1.0)
FIELDS = ("native", "fusion")


def load_fusion(path):
    frozen = read_json(path)
    return next(row for row in frozen["trials"] if row["name"] == "4_with_global_confidence_gate")


def build_models(args):
    min_devices = 1 if args.phase == "collect" else len(METHODS)
    if not min_devices <= args.devices <= torch.cuda.device_count():
        raise ValueError("CUDA-visible devices must match the requested devices")
    weights = torch.load(args.checkpoint, map_location="cpu", weights_only=True)["model"]
    models = []
    for i in range(args.devices):
        device = torch.device(f"cuda:{i}")
        model = CoverageDeiTS(**MODEL_CONFIG).eval().to(device)
        model.load_state_dict(weights, strict=True)
        models.append((model, device))
    if args.phase == "collect":
        return models
    return dict(zip(METHODS, models, strict=True))


def experiment_keys(args, index, seen):
    return {"index_sha256": sha256(index), "seen_sha256": sha256(seen),
            "checkpoint_sha256": sha256(args.checkpoint), "fusion_sha256": sha256(args.fusion),
            "offsets_yx": [list(p) for p in OFFSETS], "batch_size": args.batch_size,
            "actor_sha256": sha256(Path(__file__).with_name("coverage_actor.py")),
            "runner_sha256": sha256(Path(__file__)), "torch": torch.__version__}


def teacher_batch(model, images, labels, fusion, device):
    images = images.to(device)
    target = torch.as_tensor(labels, dtype=torch.long, device=device)
    ranks, log_prob = [], []
    with torch.inference_mode():
        for action in range(len(OFFSETS)):
            model.coverage_mode = action
            result = forward(model, images, 4, device)
            _, scores = classification_readouts(result, fusion)
            ranks.append(scores.topk(5, dim=1).indices.to(torch.int16).cpu().numpy())
            log_prob.append(scores.gather(1, target[:, None]).clamp_min(1e-12).log().squeeze(1).cpu().numpy())
            if action == 0:
                trace = model.coverage_trace
                state = {key: trace[key].cpu().numpy() for key in ("basic", "coverage", "feasible")}
    return {**state, "ranks": np.stack(ranks, 1), "log_prob": np.stack(log_prob, 1)}


def teacher_shard(models, batches, labels, fusion):
    count = min(len(models), len(batches))
    cuts = np.linspace(0, len(batches), count + 1, dtype=int)
    with ThreadPoolExecutor(max_workers=count) as pool:
        tasks = [pool.submit(lambda member, part: [teacher_batch(member[0], images, labels[ids], fusion, member[1])
                                                   for ids, images in part], member, batches[a:b])
                 for member, a, b in zip(models, cuts, cuts[1:])]
        records = [value for task in tasks for value in task.result()]
    return {key: np.concatenate([out[key] for out in records]) for key in records[0]}


def save_array(path, **payload):
    staged = path.with_suffix(".staged")
    with staged.open("wb") as stream:
        np.savez(stream, **payload)
    staged.replace(path)


def config_file(path, config):
    if path.exists() and read_json(path) != config:
        raise ValueError(f"Existing files are from a different run: {path}")
    write_json(path, config)


def collect(args, rows, keys, fusion):
    models = build_models(args)
    width = args.batch_size * 8
    config_file(args.out / "teacher_config.json", {**keys, "n": len(rows), "width": width,
                                                 "gpu": [torch.cuda.get_device_name(i) for i in range(args.devices)]})
    for start in range(0, len(rows), width):
        chosen = rows[start:start + width]
        ids = np.asarray([row["validation_id"] for row in chosen], dtype=np.int32)
        file = args.out / f"teacher-{start // width:03d}.npz"
        if not file.exists():
            paths = [args.data / row["relative_path"] for row in chosen]
            labels = np.asarray([row["class_index"] for row in chosen])
            batches = build_batches(paths, args.batch_size)
            save_array(file, ids=ids, **teacher_shard(models, batches, labels, fusion))
        with np.load(file, allow_pickle=False) as data:
            np.testing.assert_array_equal(data["ids"], ids)
        print(f"TEACHER {start + len(chosen)}/{len(rows)}", flush=True)
    write_json(args.out / "teacher_complete.json", {"n": len(rows)})


def load_teacher(out, rows, keys):
    config = read_json(out / "teacher_config.json")
    if any(config[key] != value for key, value in keys.items() if key != "runner_sha256"):
        raise ValueError("Teacher evidence does not match the experiment configuration")
    if read_json(out / "teacher_complete.json")["n"] != len(rows):
        raise ValueError("Incomplete teacher run")
    sections = []
    for start in range(0, len(rows), config["width"]):
        expected = np.asarray([row["validation_id"] for row in rows[start:start + config["width"]]])
        with np.load(out / f"teacher-{start // config['width']:03d}.npz", allow_pickle=False) as data:
            np.testing.assert_array_equal(data["ids"], expected)
            sections.append({key: data[key] for key in ("basic", "coverage", "feasible", "ranks", "log_prob")})
    return {key: np.concatenate([part[key] for part in sections]) for key in sections[0]}


def fitted_selector(features, valid, advantage, train, regularization, mode, objective):
    pair = features - features[:, :1]
    rows = train[:, None] & valid
    rows[:, 0] = False
    inputs = pair[rows]
    scale = inputs.std(0).clamp_min(0.015)
    matrix = inputs / scale
    weight = regularization * len(matrix) * torch.eye(matrix.shape[1])
    coefficients = torch.linalg.solve(matrix.T @ matrix + weight, matrix.T @ advantage[rows])
    return {"coverage": mode == "with_coverage", "objective": objective, "ridge": regularization,
            "scale": scale.tolist(), "coeffs": coefficients.tolist()}


def fit(args, rows, masks, keys, teacher):
    if (args.out / "frozen.json").exists():
        raise FileExistsError("Actor selection is already frozen")
    used = masks["previously_used"]
    train = torch.from_numpy(masks["fit"][used])
    cal = masks["calibration"][used]
    labels = np.asarray([row["class_index"] for row in rows])
    ranks = teacher["ranks"]
    truth = ranks[:, :, 0] == labels[:, None]
    raw_delta = teacher["log_prob"] - teacher["log_prob"][:, :1]
    targets = {"accuracy": (truth.astype(np.float32) - truth[:, :1].astype(np.float32)),
               "loss": raw_delta.clip(-1.0, 1.0)}
    basic, coverage = (torch.from_numpy(teacher[key]) for key in ("basic", "coverage"))
    feasible = torch.from_numpy(teacher["feasible"])
    trial_sets, winners = {}, {}
    for mode in METHODS:
        features = torch.cat((basic, coverage), -1) if mode == "with_coverage" else basic
        trials = []
        for target, values in targets.items():
            for penalty in (0.02, 0.15):
                selector = fitted_selector(features, feasible, torch.from_numpy(values), train, penalty, mode, target)
                difference = (features - features[:, :1]) / features.new_tensor(selector["scale"])
                estimates = (difference * features.new_tensor(selector["coeffs"])).sum(-1).masked_fill(~feasible, -torch.inf)
                best = estimates.max(1).values
                for rate in RATES:
                    cutoff = max(1e-8, torch.quantile(best[train], 1 - rate).item())
                    plan = {**selector, "threshold": cutoff, "fit_rate": rate}
                    choices = pick_action(basic, coverage, feasible, plan).numpy()
                    top = ranks[np.arange(len(rows)), choices]
                    evaluation = score(top[cal], labels[cal])
                    trial = {"plan": plan, "calibration": evaluation, "cal_moves": int((choices[cal] != 0).sum())}
                    trials.append(trial)
                    print(mode, target, penalty, rate, evaluation["hits1"], trial["cal_moves"], flush=True)
        winners[mode] = max(range(len(trials)), key=lambda i: (trials[i]["calibration"]["hits1"], -trials[i]["cal_moves"]))
        trial_sets[mode] = trials
    feasible_test = teacher["feasible"]
    teacher_config = read_json(args.out / "teacher_config.json")
    fit_report = {"provenance": keys, "teacher_runner_sha256": teacher_config["runner_sha256"],
                  "trials": trial_sets, "winners": winners,
                  "baseline_calibration": score(ranks[cal, 0], labels[cal]),
                  "calibration_oracle_top1": float(100 * (truth[cal] & feasible_test[cal]).any(1).mean()),
                  "splits": {key: int(value.sum()) for key, value in masks.items()}}
    write_json(args.out / "frozen.json", fit_report)
    print("LOCK", winners, "BASELINE", fit_report["baseline_calibration"], flush=True)


def infer_partition(model, device, batches, fusion, selector):
    model.coverage_mode = selector
    captured = []
    with torch.inference_mode():
        for _, images in batches:
            result = forward(model, images.to(device), 4, device)
            native, scores = classification_readouts(result, fusion)
            trace = model.coverage_trace
            top = torch.stack([head.topk(5, dim=1).indices for head in (native, scores)], 1)
            actual = torch.cat((trace["proposal"], trace["actual"], trace["previous"]), 1)
            if not torch.isfinite(scores).all().item() or not torch.isfinite(actual).all().item():
                raise RuntimeError("Invalid learned action or classification score")
            captured.append((top.to(torch.int16).cpu().numpy(), trace["choice"].to(torch.int16).cpu().numpy(),
                             actual.cpu().numpy()))
    return tuple(np.concatenate(field) for field in zip(*captured))


def verify_baseline(model, device, batches, reference, start):
    model.coverage_mode = 0
    (_, images) = batches[0]
    with torch.inference_mode():
        candidate = forward(model, images.to(device), 4, device)
        expected = forward(reference, images.to(device), 4, device)
        for field in ("x_glance", "x_focus", "actions"):
            for from_model, from_wrapper in zip(expected[field], candidate[field], strict=True):
                torch.testing.assert_close(from_model, from_wrapper, atol=0, rtol=0)
        trace = model.coverage_trace
        torch.testing.assert_close(trace["actual"], trace["proposal"], atol=0, rtol=0)
    print(f"BASELINE_EQUIVALENT {start} {len(images)}", flush=True)


def cached_comparison(path, rows):
    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        cached = list(csv.DictReader(stream))
    n = len(rows)
    if len(cached) != n or any(row["filename"] != old["filename"] or row["class_index"] != int(old["class_index"])
                              for row, old in zip(rows, cached, strict=True)):
        raise ValueError("Full comparison paths or labels are different")
    return np.stack([np.asarray([[int(row[f"{name}_rank{k}"]) for k in range(1, 6)] for row in cached], dtype=np.int16)
                     for name in ("baseline4", "4_with_global_confidence_gate")], 1)


def summarize(args, rows, data, frozen):
    truth = np.asarray([row["class_index"] for row in rows])
    groups = group_masks(args, rows, split_masks(rows, args.data / "full_seen.txt"))
    prior = cached_comparison(args.prior, rows)
    predictions = {"reference": prior, **{name: data[name][0] for name in METHODS}}
    decisions = {name: data[name][1] for name in METHODS}
    coordinates = {name: data[name][2] for name in METHODS}
    report = {}
    for name, top in predictions.items():
        report[name] = {}
        for group, mask in groups.items():
            target = truth[mask]
            result = {}
            for i, field in enumerate(FIELDS):
                values = top[mask, i]
                entry = score(values, target)
                for ref in ("reference", "no_coverage"):
                    if ref == name or (ref == "no_coverage" and name != "with_coverage"):
                        continue
                    aligned = predictions[ref][mask, i]
                    entry[f"top1_vs_{ref}"] = paired_class_stats(aligned[:, 0] == target, values[:, 0] == target, target)
                    entry[f"top5_vs_{ref}"] = paired_class_stats((aligned == target[:, None]).any(1),
                                                               (values == target[:, None]).any(1), target)
                result[field] = entry
            if name in decisions:
                result["position_switches"] = int((decisions[name][mask] != 0).sum())
                boxes = coordinates[name][mask]
                prev, fixed, chosen = boxes[:, 4:6], boxes[:, :2], boxes[:, 2:4]
                for key, centers in (("prior_actor_overlap", fixed), ("learned_actor_overlap", chosen)):
                    gap = np.abs((centers - prev) * (288 - 112))
                    result[key] = float(np.maximum(0, 1 - gap / 112).prod(1).mean())
            report[name][group] = result
        print("RESULT", name, report[name]["all"], report[name]["unseen"], flush=True)
    path = args.out / "predictions.csv.gz"
    staged = path.with_suffix(".staged")
    with gzip.open(staged, "wt", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["validation_id", "filename", "class_index",
                         *[f"{name}_{field}_rank{k}" for name in predictions for field in FIELDS for k in range(1, 6)],
                         *[f"{method}_{field}" for method in METHODS
                           for field in ("action", "proposal_y", "proposal_x", "selected_y", "selected_x", "previous_y", "previous_x")]])
        for i, row in enumerate(rows):
            writer.writerow([row["validation_id"], row["filename"], truth[i],
                             *[label for top in predictions.values() for label in top[i].reshape(-1)],
                             *[value for name in METHODS for value in (decisions[name][i], *coordinates[name][i])]])
    staged.replace(path)
    write_json(args.out / "metrics.json", {"provenance": frozen["provenance"], "scores": report,
                                          "frozen_sha256": sha256(args.out / "frozen.json"),
                                          "baseline_predictions_sha256": sha256(args.prior),
                                          "predictions_sha256": sha256(path)})


def evaluate(args, rows, keys, fusion):
    frozen = read_json(args.out / "frozen.json")
    if keys != frozen["provenance"]:
        raise ValueError("Full evaluation inputs differ from the Actor fit")
    models = build_models(args)
    config_file(args.out / "eval_config.json",
                {**keys, "n": len(rows), "frozen_sha256": sha256(args.out / "frozen.json"),
                 "baseline_predictions_sha256": sha256(args.prior)})
    comparison_shards = {0, 24, 47}
    weights = torch.load(args.checkpoint, map_location="cpu", weights_only=True)["model"]
    reference = dynamic_deitS(**MODEL_CONFIG).eval().to(models[METHODS[0]][1])
    reference.load_state_dict(weights, strict=True)
    del weights
    data = {name: ([], [], []) for name in METHODS}
    width = args.batch_size * 16
    for start in range(0, len(rows), width):
        subset = rows[start:start + width]
        ids = np.asarray([row["validation_id"] for row in subset], dtype=np.int32)
        shard_no = start // width
        path = args.out / f"full-{shard_no:03d}.npz"
        if not path.exists() or shard_no in comparison_shards:
            paths = [args.data / row["relative_path"] for row in subset]
            batches = build_batches(paths, args.batch_size)
        if shard_no in comparison_shards:
            verify_baseline(*models[METHODS[0]], batches, reference, start)
        if not path.exists():
            with ThreadPoolExecutor(max_workers=len(METHODS)) as pool:
                tasks = {name: pool.submit(infer_partition, *models[name], batches, fusion,
                                           frozen["trials"][name][frozen["winners"][name]]["plan"])
                         for name in METHODS}
                output = {f"{name}_{i}": value for name, task in tasks.items() for i, value in enumerate(task.result())}
            save_array(path, ids=ids, **output)
        with np.load(path, allow_pickle=False) as source:
            np.testing.assert_array_equal(source["ids"], ids)
            for name in METHODS:
                for i, buffer in enumerate(data[name]):
                    buffer.append(source[f"{name}_{i}"])
        print(f"FULL {start + len(subset)}/{len(rows)}", flush=True)
    summarize(args, rows, {name: tuple(np.concatenate(group) for group in parts) for name, parts in data.items()},
              frozen)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("collect", "fit", "evaluate"), required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--fusion", type=Path, required=True)
    parser.add_argument("--prior", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--devices", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    if args.phase == "evaluate" and not args.prior:
        parser.error("--prior is required for full evaluation")
    torch.set_num_threads(4)
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", message="Default grid_sample")
    index = args.data / "validation-index.jsonl"
    seen = args.data / "full_seen.txt"
    rows = load_index(index)
    masks = split_masks(rows, seen)
    development = [row for row, included in zip(rows, masks["previously_used"], strict=True) if included]
    args.out.mkdir(parents=True, exist_ok=True)
    keys = experiment_keys(args, index, seen)
    fusion = load_fusion(args.fusion)
    if args.phase == "collect":
        collect(args, development, keys, fusion)
    elif args.phase == "fit":
        fit(args, development, masks, keys, load_teacher(args.out, development, keys))
    else:
        evaluate(args, rows, keys, fusion)


if __name__ == "__main__":
    main()
