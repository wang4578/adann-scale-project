import argparse
import csv
import gzip
from pathlib import Path
import warnings

import numpy as np
import torch

from collect_architecture_trace import score_heads
from evaluate_adaptive_readouts import fuse, read_json, score, write_json
from evaluate_learned_scale import paired_class_stats, sha256
from evaluate_mobile_global import create_model, input_transforms, paired_batches
from evaluate_rgb_scale import MODEL_CONFIG, forward
from evaluate_view_fusion import current_plan, decide
from models.dynamic_deitS import dynamic_deitS


def main():
    parser = argparse.ArgumentParser()
    for name in ("data", "checkpoint", "recurrent", "mobile", "frozen", "single", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=40)
    args = parser.parse_args()
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", message="Default grid_sample")
    torch.set_num_threads(4)
    rows = read_json(args.data / "reserve-index.json")
    training = read_json(args.data / "fit-index.json")
    labels = np.asarray([row["class_index"] for row in rows], dtype=np.int64)
    reserve_hashes = {row["sha256"] for row in rows}
    if (len(reserve_hashes) != 2000 or not np.array_equal(np.bincount(labels), np.full(1000, 2))
            or not reserve_hashes.isdisjoint(row["sha256"] for row in training)):
        raise ValueError("Expected the sealed class-balanced V2 reserve")
    frozen = read_json(args.frozen)
    mobile = read_json(args.mobile / "export.json")
    for name, path in (("checkpoint", args.checkpoint), ("recurrent", args.recurrent),
                       ("mobile", args.mobile / "export.json")):
        if frozen["provenance"][name] != sha256(path):
            raise ValueError(f"Reserve inputs differ from the locked model: {name}")
    if mobile["export_sha256"] != sha256(args.mobile / "global-mobile.pt"):
        raise ValueError("The exported branch differs from its manifest")
    device = torch.device("cuda:0")
    baseline = dynamic_deitS(**MODEL_CONFIG).eval()
    baseline.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True)["model"], strict=True)
    baseline.requires_grad_(False).to(device)
    net, strength = create_model(args, device)
    recipe = current_plan(read_json(args.single))
    winner = frozen["winner"]
    transforms = input_transforms(mobile, frozen["provenance"]["field"])
    paths = [args.data / row["relative_path"] for row in rows]
    batches = []
    for local, whole in paired_batches(paths, transforms, args.batch_size, device):
        old = score_heads(forward(baseline, local, 4, device))
        new = net.observed(local, whole, device, strength if winner["family"] == "gated_updates" else 0.0)
        choices = (decide(old, recipe), new[:, 5], fuse(new, winner["plan"]))
        batches.append(torch.stack([value.topk(5, 1).indices for value in choices], 1).cpu().numpy())
    predictions = np.concatenate(batches)
    metrics = {"n": len(rows), "scores": {}, "paired": {},
               "frozen_sha256": sha256(args.frozen), "reserve_sha256": sha256(args.data / "reserve-index.json")}
    names = ("baseline", "mobile_alone", "mobile_global_adann")
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "predictions.csv.gz"
    with gzip.open(path, "wt", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("sha256", "class_index", *[f"{name}_rank{k}" for name in names for k in range(1, 6)]))
        for row, choices in zip(rows, predictions, strict=True):
            writer.writerow((row["sha256"], row["class_index"], *choices.flatten()))
    for i, name in enumerate(names):
        metrics["scores"][name] = score(predictions[:, i], labels)
        if i:
            metrics["paired"][name] = {}
            for k in (1, 5):
                control = (predictions[:, 0, :k] == labels[:, None]).any(axis=1)
                candidate = (predictions[:, i, :k] == labels[:, None]).any(axis=1)
                metrics["paired"][name][f"top{k}"] = paired_class_stats(control, candidate, labels)
    metrics["predictions_sha256"] = sha256(path)
    write_json(args.out / "metrics.json", metrics)
    print(metrics, flush=True)


if __name__ == "__main__":
    main()
