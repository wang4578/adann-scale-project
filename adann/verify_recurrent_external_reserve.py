import argparse
from pathlib import Path
import warnings

import numpy as np
import torch

from evaluate_adaptive_readouts import read_json, score, write_json
from evaluate_learned_scale import paired_class_stats, sha256
from evaluate_view_fusion import current_plan
from train_native_recurrent_architecture import create_model, infer


def main():
    parser = argparse.ArgumentParser()
    for key in ("extra", "checkpoint", "single", "frozen", "out"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    args = parser.parse_args()
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", message="Default grid_sample")
    torch.set_num_threads(4)
    model_file = torch.load(args.frozen, weights_only=True, map_location="cpu")
    provenance = model_file["provenance"]
    for key, path in (("checkpoint_sha256", args.checkpoint), ("single_sha256", args.single),
                      ("extra_sha256", args.extra / "training-config.json")):
        if provenance[key] != sha256(path):
            raise ValueError("The reserve evaluation inputs differ from the frozen run")
    data = read_json(args.extra / "training-index.json")
    classes = [[] for _ in range(1000)]
    for i, row in enumerate(data):
        classes[row["class_index"]].append(i)
    kept = sorted(i for candidates in classes
                  for i in sorted(candidates, key=lambda j: data[j]["sha256"])[-2:])
    if len(kept) != 2000:
        raise ValueError("The held-out external corpus must have two images per class")
    paths = [args.extra / data[i]["relative_path"] for i in kept]
    labels = np.asarray([data[i]["class_index"] for i in kept], dtype=np.int64)
    assert np.array_equal(np.bincount(labels), np.full(1000, 2))
    single = current_plan(read_json(args.single))
    device = torch.device("cuda:0")
    winner = model_file["winner"]
    instance = create_model(args, device, winner["state"])
    instance.strength = 0
    original = []
    improved = []
    for offset in range(0, len(paths), 256):
        selected = paths[offset:offset + 256]
        instance.strength = 0
        original.append(infer(instance, selected, single, device))
        instance.strength = winner["strength"]
        improved.append(infer(instance, selected, single, device))
    original, improved = np.concatenate(original), np.concatenate(improved)
    before, after = original == labels[:, None], improved == labels[:, None]
    metrics = {"n": len(labels), "strength": winner["strength"],
               "baseline": score(original, labels), "recurrent": score(improved, labels),
               "paired_top1": paired_class_stats(before[:, 0], after[:, 0], labels),
               "paired_top5": paired_class_stats(before.any(1), after.any(1), labels),
               "frozen_sha256": sha256(args.frozen), "reserve": "two largest SHA-256 identifiers per category"}
    write_json(args.out, metrics)
    print(metrics, flush=True)


if __name__ == "__main__":
    main()
