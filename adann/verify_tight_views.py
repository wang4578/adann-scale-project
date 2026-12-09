import argparse
from pathlib import Path
import warnings

import numpy as np
import torch

from evaluate_adaptive_readouts import read_json, write_json
from evaluate_full_second96 import load_index
from evaluate_learned_scale import build_batches
from evaluate_rgb_scale import MODEL_CONFIG, sha256
from evaluate_tight_views import INPUT_SIZES, decisions, predict, previous_scheme, views_to_probabilities
from evaluate_view_fusion import current_plan, decide
from models.dynamic_deitS import dynamic_deitS
from verify_view_fusion import results_for_file


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--caches", type=Path, nargs=6, required=True)
    parser.add_argument("--single", type=Path, required=True)
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--frozen", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", message="Default grid_sample")
    cached = [read_json(path / "config.json") for path in args.caches]
    config = cached[0]
    frozen = read_json(args.frozen)
    index = args.data / "validation-index.jsonl"
    if cached != frozen["provenance"]["views"] or sha256(index) != config["dataset_index_sha256"]:
        raise ValueError("The verification inputs differ from the frozen run")
    if sha256(args.checkpoint) != config["checkpoint_sha256"]:
        raise ValueError("The verification checkpoint differs from the cached run")
    if sha256(args.single) != frozen["provenance"]["single_sha256"] or sha256(args.prior) != frozen["provenance"]["prior_sha256"]:
        raise ValueError("The reference fusion changed since selection")
    single, prior = current_plan(read_json(args.single)), previous_scheme(args.prior)
    winners = [next(plan for plan in frozen["grid"][family] if plan["name"] == name)
               for family, name in frozen["winners"].items()]
    rows = load_index(index)
    device = torch.device("cuda:0")
    model = dynamic_deitS(**MODEL_CONFIG).eval().to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True)["model"], strict=True)
    batch = config["batch_size"]
    checks = {plan["name"]: {"images": 0, "top1_disagreements": 0, "max_abs_score_delta": 0} for plan in winners}
    for shard_no in (0, 19, 45):
        start = shard_no * config["shard_size"]
        selected = rows[start:start + batch]
        paths = [args.data / row["relative_path"] for row in selected]
        ids = [row["validation_id"] for row in selected]
        raw = torch.from_numpy(np.concatenate([results_for_file(cache / f"shard-{shard_no:03d}.npz", batch, ids)
                                              for cache in args.caches], axis=1))
        probs, old = views_to_probabilities(raw, single), decide(raw[:, prior["heads"]], prior)
        views = []
        for side in INPUT_SIZES[::2]:
            (_, image), = build_batches(paths, batch, resize_shorter=side)
            image = image.to(device)
            views.extend((image, image.flip(-1)))
        with torch.inference_mode():
            for plan in winners:
                live = predict(model, views, single, prior, plan).cpu()
                expected = decisions(raw, probs, old, plan)
                entry = checks[plan["name"]]
                entry["images"] += batch
                entry["top1_disagreements"] += int((live.argmax(1) != expected.argmax(1)).sum())
                entry["max_abs_score_delta"] = max(entry["max_abs_score_delta"], (live - expected).abs().max().item())
    write_json(args.out, {"checks": checks, "frozen_sha256": sha256(args.frozen), "gpu": torch.cuda.get_device_name(device)})
    print(checks, flush=True)
    if any(entry["top1_disagreements"] for entry in checks.values()):
        raise RuntimeError("Live top-1 differs from the readout-based evaluation")


if __name__ == "__main__":
    main()
