import argparse
from pathlib import Path
import warnings

import numpy as np
import torch
from torch.nn.functional import adaptive_avg_pool2d

from collect_architecture_trace import initialize
from evaluate_adaptive_readouts import read_json, write_json
from evaluate_full_second96 import load_index
from evaluate_learned_scale import build_batches, sha256


def inspect_fullnet(model, images, device):
    spatial = []

    def keep_tokens(module, before, after):
        side = int(after.shape[1] ** 0.5)
        grid = after.float().transpose(1, 2).reshape(len(after), -1, side, side)
        pool = adaptive_avg_pool2d(grid, (5, 5)).flatten(2).transpose(1, 2)
        spatial.append(pool.to(torch.float16).cpu().numpy())

    handle = model.focus_net.norm.register_forward_hook(keep_tokens)
    try:
        logits = []
        with torch.inference_mode(), torch.autocast(device_type=device.type, enabled=True):
            for _, data in build_batches(images, 64):
                logits.append(model.infer_focus_net_only(data.to(device)).float().cpu().numpy())
    finally:
        handle.remove()
    if len(spatial) != len(logits):
        raise RuntimeError("Global spatial output was not captured exactly once per original batch")
    return np.concatenate(spatial), np.concatenate(logits)


def reference_batch(args, mode, part, ids):
    if mode == "validation":
        path = args.original / f"shard-{part:03d}.npz"
        with np.load(path, allow_pickle=False) as source:
            np.testing.assert_array_equal(source["ids"], ids)
            return source["logits"][:, 5]
    path = args.extra / f"training-{part:03d}.npz"
    with np.load(path, allow_pickle=False) as evidence:
        np.testing.assert_array_equal(evidence["ids"], ids)
        return evidence["views"][:, 0, 5]


def collect(args, mode, model, device):
    root = args.data if mode == "validation" else args.extra
    index = args.data / "validation-index.jsonl" if mode == "validation" else args.extra / "training-index.json"
    rows = load_index(index) if mode == "validation" else read_json(index)
    sorted_ids = np.asarray([row["validation_id"] for row in rows], dtype=np.int32) if mode == "validation" else np.arange(len(rows),dtype=np.int32)
    width = read_json(args.original / "config.json")["shard_size"] if mode == "validation" else read_json(args.extra / "training-config.json")["width"]
    folder = args.out / mode
    folder.mkdir(parents=True, exist_ok=True)
    config = {"n": len(rows), "width": width, "kind": mode, "checkpoint_sha256": sha256(args.checkpoint),
              "index_sha256": sha256(index), "mode": "existing_160_branch", "out_grid": 5,
              "collector_sha256": sha256(Path(__file__))}
    conf = folder / "config.json"
    if conf.exists() and read_json(conf) != config:
        raise ValueError("Existing spatial features use a different index or model")
    write_json(conf, config)
    for start in range(0, len(rows), width):
        chosen = rows[start:start + width]
        ids = sorted_ids[start:start + width]
        index_part = start // width
        path = folder / f"spatial-{index_part:03d}.npz"
        if not path.exists():
            images = [root / row["relative_path"] for row in chosen]
            vectors, actual = inspect_fullnet(model, images, device)
            cached = reference_batch(args, mode, index_part, ids)
            np.testing.assert_array_equal(actual, cached)
            staged = path.with_suffix(".staged")
            with staged.open("wb") as stream:
                np.savez(stream, ids=ids, vectors=vectors)
            staged.replace(path)
        with np.load(path, allow_pickle=False) as source:
            np.testing.assert_array_equal(source["ids"], ids)
        print(f"GLOBAL_SPATIAL {mode} {start + len(chosen)}/{len(rows)}", flush=True)
    write_json(folder / "complete.json", {"n": len(rows), "global_logits_match_native": True})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--extra", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--kinds", nargs="+", choices=("validation", "extra"), default=["validation", "extra"])
    args = parser.parse_args()
    warnings.filterwarnings("ignore", category=FutureWarning)
    torch.set_num_threads(4)
    device = torch.device("cuda:0")
    model = initialize(args.checkpoint, device)
    for mode in args.kinds:
        collect(args, mode, model, device)


if __name__ == "__main__":
    main()
