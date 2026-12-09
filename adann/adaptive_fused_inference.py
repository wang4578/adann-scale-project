import argparse
import json
from pathlib import Path
import warnings

import numpy as np
import torch

from collect_adaptive_readouts import HEADS
from evaluate_adaptive_readouts import fuse, read_json, write_json
from evaluate_full_second96 import load_index
from evaluate_learned_scale import build_batches
from evaluate_rgb_scale import MODEL_CONFIG, forward, sha256
from models.dynamic_deitS import dynamic_deitS


def collect_prefix(result, budget, use_global):
    heads = [result["x_glance"][0], *result["x_focus"][:budget]]
    if use_global:
        heads.extend([heads[-1]] * (5 - len(heads)))
        heads.append(result["outputs_reg_focus_net"])
    return torch.stack(heads, dim=1)


def predict(model, images, scheme):
    budget = scheme["budget"]
    result = forward(model, images, budget, images.device)
    readouts = collect_prefix(result, budget, 5 in scheme["heads"])
    return fuse(readouts, scheme)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--frozen", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", message="Default grid_sample")
    frozen = read_json(args.frozen)
    config = read_json(args.cache / "config.json")
    if config != frozen["provenance"]["readouts"] or sha256(args.checkpoint) != config["checkpoint_sha256"]:
        raise ValueError("Live inference must use the frozen checkpoint and cached configuration")
    index = args.data / "validation-index.jsonl"
    if sha256(index) != config["dataset_index_sha256"]:
        raise ValueError("Live inference uses a different index")
    rows = load_index(index)
    device = torch.device("cuda:0")
    model = dynamic_deitS(**MODEL_CONFIG).eval().to(device)
    model.load_state_dict(torch.load(args.checkpoint, weights_only=True, map_location="cpu")["model"], strict=True)
    winners = [p for p in frozen["trials"] if p["name"] in frozen["shortlist"]]
    results = {p["name"]: {"tested": 0, "max_abs_score_delta": 0.0, "top1_disagreements": 0} for p in winners}
    width = config["batch_size"]
    for shard_id in (0, 24, 47):
        start = shard_id * config["shard_size"]
        selected = rows[start:start + width]
        paths = [args.data / row["relative_path"] for row in selected]
        (_, images), = build_batches(paths, width)
        images = images.to(device)
        with np.load(args.cache / f"shard-{shard_id:03d}.npz", allow_pickle=False) as data:
            np.testing.assert_array_equal(data["ids"][:width], [row["validation_id"] for row in selected])
            logits = torch.from_numpy(data["logits"][:width])
        for budget in (2, 4):
            output = forward(model, images, budget, device)
            prefix = collect_prefix(output, budget, True).cpu().float()
            relevant = [*range(budget + 1), HEADS.index("global160")]
            torch.testing.assert_close(prefix[:, relevant], logits[:, relevant], rtol=0, atol=0)
        for plan in winners:
            live = predict(model, images, plan).cpu()
            cached = fuse(logits, plan)
            result = results[plan["name"]]
            result["tested"] += len(images)
            result["max_abs_score_delta"] = max(result["max_abs_score_delta"], (live - cached).abs().max().item())
            result["top1_disagreements"] += int((live.argmax(1) != cached.argmax(1)).sum())
    if any(result["top1_disagreements"] for result in results.values()):
        raise RuntimeError(f"Live inference disagrees with cached evaluation: {results}")
    write_json(args.out, {"prediction_matches": results, "prefix_heads_exact": True,
                          "gpu": torch.cuda.get_device_name(device)})
    print(json.dumps(results), flush=True)


if __name__ == "__main__":
    main()
