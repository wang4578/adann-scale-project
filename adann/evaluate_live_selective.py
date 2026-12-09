import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import gzip
from pathlib import Path
import warnings

import numpy as np
import torch

from evaluate_adaptive_readouts import read_json, score, split_masks, write_json
from evaluate_full_second96 import load_index
from evaluate_learned_scale import build_batches, paired_class_stats, sha256
from evaluate_rgb_scale import MODEL_CONFIG
from evaluate_selective_views import predict_selective
from evaluate_view_fusion import group_masks
from models.dynamic_deitS import dynamic_deitS


def predict_batches(model, device, batches, single, double, policy):
    ranks, routed = [], []
    with torch.inference_mode():
        for _, images in batches:
            scores, mask = predict_selective(model, images.to(device), single, double, policy)
            if not torch.isfinite(scores).all().item():
                raise RuntimeError("Selective inference produced a nonfinite score")
            ranks.append(scores.topk(5, dim=1).indices.to(torch.int16).cpu().numpy())
            routed.append(mask.cpu().numpy())
    return np.concatenate(ranks), np.concatenate(routed)


def predict_shard(models, batches, single, double, policy):
    count = min(len(models), len(batches))
    cuts = np.linspace(0, len(batches), count + 1, dtype=int)
    with ThreadPoolExecutor(max_workers=count) as pool:
        tasks = [pool.submit(predict_batches, model, device, batches[start:end], single, double, policy)
                 for (model, device), start, end in zip(models, cuts, cuts[1:])]
        outputs = [task.result() for task in tasks]
    return tuple(np.concatenate(data) for data in zip(*outputs))


def references(path, rows, names):
    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        cached = list(csv.DictReader(stream))
    if len(cached) != len(rows) or any(record["filename"] != row["filename"] or
                                       int(record["class_index"]) != row["class_index"]
                                       for record, row in zip(cached, rows, strict=True)):
        raise ValueError("The cached comparison uses a different ImageNet order")
    return {name: np.asarray([[int(row[f"{name}_rank{k}"]) for k in range(1, 6)] for row in cached]) for name in names}


def summarize(args, rows, top, route, config, names):
    truth = np.asarray([row["class_index"] for row in rows])
    groups = group_masks(args, rows, split_masks(rows, args.data / "full_seen.txt"))
    compared = references(args.comparisons, rows, names)
    results = {}
    for subset, mask in groups.items():
        actual, prediction = truth[mask], top[mask]
        stats = score(prediction, actual)
        stats["mirrored_images"] = int(route[mask].sum())
        stats["mean_local_observations"] = 4 + 4 * float(route[mask].mean())
        stats["mean_view_count"] = 1 + float(route[mask].mean())
        for name, values in compared.items():
            old = values[mask]
            stats[f"top1_vs_{name}"] = paired_class_stats(old[:, 0] == actual, prediction[:, 0] == actual, actual)
            stats[f"top5_vs_{name}"] = paired_class_stats((old == actual[:, None]).any(1),
                                                       (prediction == actual[:, None]).any(1), actual)
        results[subset] = stats
    prediction_path = args.out / "predictions.csv.gz"
    staged = prediction_path.with_suffix(".staged")
    with gzip.open(staged, "wt", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["validation_id", "filename", "class_index", "mirror", *[f"rank{k}" for k in range(1, 6)]])
        for row, ranks, mirror in zip(rows, top, route, strict=True):
            writer.writerow([row["validation_id"], row["filename"], row["class_index"], int(mirror), *ranks])
    staged.replace(prediction_path)
    write_json(args.out / "metrics.json", {"config": config, "scores": results,
                                          "prediction_sha256": sha256(prediction_path)})
    print("LIVE_SELECTIVE", results["all"], results["unseen"], flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--frozen", type=Path, required=True)
    parser.add_argument("--comparisons", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--devices", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    if not 1 <= args.devices <= torch.cuda.device_count():
        parser.error("CUDA-visible devices do not match the requested devices")
    torch.set_num_threads(4)
    torch.manual_seed(42)
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", message="Default grid_sample")
    warnings.filterwarnings("ignore", message=r"std_mean\(\): degrees of freedom")
    args.out.mkdir(parents=True, exist_ok=True)
    index = args.data / "validation-index.jsonl"
    seen = args.data / "full_seen.txt"
    frozen = read_json(args.frozen)
    if sha256(seen) != frozen["provenance"]["seen"]:
        raise ValueError("Development split changed since route selection")
    single, double = (frozen["provenance"][name] for name in ("single", "double"))
    policy = next(trial for trial in frozen["trials"] if trial["name"] == frozen["winners"]["0.25"])
    rows = load_index(index)
    width = 16 * args.batch_size
    config = {"n": len(rows), "index_sha256": sha256(index), "checkpoint_sha256": sha256(args.checkpoint),
              "frozen_sha256": sha256(args.frozen), "comparisons_sha256": sha256(args.comparisons),
              "policy": policy["name"], "batch_size": args.batch_size, "shard_size": width,
              "torch": torch.__version__, "gpu": [torch.cuda.get_device_name(i) for i in range(args.devices)],
              "code_sha256": sha256(Path(__file__))}
    config_path = args.out / "config.json"
    if config_path.exists() and read_json(config_path) != config:
        raise ValueError("The selective run cannot be resumed under a different configuration")
    write_json(config_path, config)
    weights = torch.load(args.checkpoint, weights_only=True, map_location="cpu")["model"]
    models = []
    for number in range(args.devices):
        device = torch.device(f"cuda:{number}")
        model = dynamic_deitS(**MODEL_CONFIG).eval().to(device)
        model.load_state_dict(weights, strict=True)
        models.append((model, device))
    del weights
    top, route = [], []
    for start in range(0, len(rows), width):
        selected = rows[start:start + width]
        ids = np.asarray([row["validation_id"] for row in selected], dtype=np.int32)
        path = args.out / f"live-{start // width:03d}.npz"
        if not path.exists():
            paths = [args.data / row["relative_path"] for row in selected]
            batches = build_batches(paths, args.batch_size)
            ranks, mirror = predict_shard(models, batches, single, double, policy)
            staged = path.with_suffix(".staged")
            with staged.open("wb") as stream:
                np.savez(stream, ids=ids, ranks=ranks, mirror=mirror)
            staged.replace(path)
        with np.load(path, allow_pickle=False) as part:
            np.testing.assert_array_equal(part["ids"], ids)
            top.append(part["ranks"])
            route.append(part["mirror"])
        print(f"LIVE {start + len(selected)}/{len(rows)}", flush=True)
    summarize(args, rows, np.concatenate(top), np.concatenate(route), config,
              ("original_focus4", "previous_fusion", double["name"]))


if __name__ == "__main__":
    main()
