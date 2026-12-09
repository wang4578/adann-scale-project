import argparse
from pathlib import Path
import warnings

import numpy as np
import torch

from evaluate_adaptive_readouts import read_json, write_json
from evaluate_full_second96 import load_index
from evaluate_learned_scale import build_batches
from evaluate_rgb_scale import MODEL_CONFIG, sha256
from evaluate_scale_views import predict
from evaluate_view_fusion import decide
from models.dynamic_deitS import dynamic_deitS
from verify_view_fusion import results_for_file


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--caches", type=Path, nargs=4, required=True)
    parser.add_argument("--frozen", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", message="Default grid_sample")
    torch.set_num_threads(4)
    frozen = read_json(args.frozen)
    configs = [read_json(cache / "config.json") for cache in args.caches]
    index = args.data / "validation-index.jsonl"
    if configs != frozen["provenance"]["views"] or configs[0]["dataset_index_sha256"] != sha256(index):
        raise ValueError("Evaluation views differ from the frozen fit")
    if configs[0]["checkpoint_sha256"] != sha256(args.checkpoint):
        raise ValueError("Checkpoint differs from the cached forward pass")
    rows = load_index(index)
    model = dynamic_deitS(**MODEL_CONFIG).eval().to("cuda:0")
    model.load_state_dict(torch.load(args.checkpoint, weights_only=True, map_location="cpu")["model"], strict=True)
    winners = [next(plan for plan in frozen["grid"][budget] if plan["name"] == name)
               for budget, name in frozen["winners"].items()]
    checks = {trial["name"]: {"images": 0, "top1_disagreements": 0, "max_abs_score_delta": 0}
              for trial in winners}
    device = torch.device("cuda:0")
    batch = configs[0]["batch_size"]
    for shard_no in (0, 19, 45):
        start = shard_no * configs[0]["shard_size"]
        subset = rows[start:start + batch]
        paths = [args.data / row["relative_path"] for row in subset]
        ids = [row["validation_id"] for row in subset]
        shards = [results_for_file(cache / f"shard-{shard_no:03d}.npz", batch, ids) for cache in args.caches]
        (_, original), = build_batches(paths, batch, resize_shorter=311)
        (_, wide), = build_batches(paths, batch, resize_shorter=288)
        original, wide = original.to(device), wide.to(device)
        inputs = (original, original.flip(-1), wide, wide.flip(-1))
        cache = torch.from_numpy(np.concatenate(shards, axis=1))
        for plan in winners:
            scores = predict(model, inputs, plan).cpu()
            baseline = decide(cache[:, plan["heads"]], plan)
            entry = checks[plan["name"]]
            entry["images"] += batch
            entry["top1_disagreements"] += int((scores.argmax(1) != baseline.argmax(1)).sum())
            entry["max_abs_score_delta"] = max(entry["max_abs_score_delta"], (scores - baseline).abs().max().item())
    if any(entry["top1_disagreements"] for entry in checks.values()):
        raise RuntimeError(f"Live predictions disagree with cached predictions: {checks}")
    write_json(args.out, {"checks": checks, "gpu": torch.cuda.get_device_name(device),
                          "frozen_sha256": sha256(args.frozen)})
    print(checks, flush=True)


if __name__ == "__main__":
    main()
