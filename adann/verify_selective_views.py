import argparse
from pathlib import Path
import warnings

import numpy as np
import torch

from evaluate_adaptive_readouts import read_json, write_json
from evaluate_full_second96 import load_index
from evaluate_learned_scale import build_batches
from evaluate_rgb_scale import MODEL_CONFIG, sha256
from evaluate_selective_views import policy_score, predict_selective, routing_features
from evaluate_view_fusion import decide
from models.dynamic_deitS import dynamic_deitS
from verify_view_fusion import results_for_file


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--mirror", type=Path, required=True)
    parser.add_argument("--frozen", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", message="Default grid_sample")
    torch.set_num_threads(4)
    config = read_json(args.original / "config.json")
    frozen = read_json(args.frozen)
    index = args.data / "validation-index.jsonl"
    if sha256(args.checkpoint) != config["checkpoint_sha256"] or sha256(index) != config["dataset_index_sha256"]:
        raise ValueError("Checkpoint or index differs from the cached run")
    rows = load_index(index)
    single, double = (frozen["provenance"][name] for name in ("single", "double"))
    policies = [policy for policy in frozen["trials"] if policy["name"] in frozen["winners"].values()]
    checks = {policy["name"]: {"images": 0, "mirror_calls": 0, "route_disagreements": 0, "top1_disagreements": 0}
              for policy in policies}
    device = torch.device("cuda:0")
    model = dynamic_deitS(**MODEL_CONFIG).eval().to(device)
    model.load_state_dict(torch.load(args.checkpoint, weights_only=True, map_location="cpu")["model"], strict=True)
    batch = config["batch_size"]
    for shard_no in (0, 19, 45):
        start = shard_no * config["shard_size"]
        subset = rows[start:start + batch]
        paths = [args.data / row["relative_path"] for row in subset]
        ids = [row["validation_id"] for row in subset]
        arrays = [results_for_file(cache / f"shard-{shard_no:03d}.npz", batch, ids)
                  for cache in (args.original, args.mirror)]
        cache = torch.from_numpy(np.concatenate(arrays, axis=1))
        primary = decide(cache[:, single["heads"]], single)
        secondary = decide(cache[:, double["heads"]], double)
        features = routing_features(primary, cache[:, :6])
        (_, images), = build_batches(paths, batch)
        images = images.to(device)
        for policy in policies:
            expected_gate = policy_score(features, policy) >= policy["threshold"]
            expected_top = torch.where(expected_gate[:, None], secondary, primary).argmax(1)
            prediction, gate = predict_selective(model, images, single, double, policy)
            entry = checks[policy["name"]]
            entry["images"] += batch
            entry["mirror_calls"] += int(gate.sum())
            entry["route_disagreements"] += int((gate.cpu() != expected_gate).sum())
            entry["top1_disagreements"] += int((prediction.argmax(1).cpu() != expected_top).sum())
    write_json(args.out, {"checks": checks, "frozen_sha256": sha256(args.frozen), "gpu": torch.cuda.get_device_name(device)})
    print(checks, flush=True)
    if any(item["route_disagreements"] or item["top1_disagreements"] for item in checks.values()):
        raise RuntimeError("Live selective inference differs from the cached replay")


if __name__ == "__main__":
    main()
