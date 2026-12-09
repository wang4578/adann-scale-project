import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import warnings

import numpy as np
import torch

from evaluate_full_second96 import load_index
from evaluate_learned_scale import build_batches, save, sha256
from evaluate_rgb_scale import MODEL_CONFIG, forward
from models.dynamic_deitS import dynamic_deitS


HEADS = ("glance", "focus1", "focus2", "focus3", "focus4", "global160")


def readouts(model, batches, device):
    logits, top = [], []
    for _, images in batches:
        result = forward(model, images.to(device), 4, device)
        native = [*result["x_glance"], *result["x_focus"], result["outputs_reg_focus_net"]]
        heads = torch.stack(native, dim=1).float()
        if heads.shape[1:] != (len(HEADS), 1000) or not torch.isfinite(heads).all().item():
            raise RuntimeError("Invalid AdaptiveNN readout tensor")
        logits.append(heads.cpu().numpy())
        top.append(torch.stack([head.topk(5, dim=1).indices for head in native], 1).to(torch.int16).cpu().numpy())
    return np.concatenate(logits), np.concatenate(top)


def process_shard(models, batches):
    count = min(len(models), len(batches))
    cuts = np.linspace(0, len(batches), count + 1, dtype=int)
    with ThreadPoolExecutor(max_workers=count) as executor:
        jobs = [executor.submit(readouts, model, batches[left:right], device)
                for (model, device), left, right in zip(models, cuts, cuts[1:])]
        outputs = [job.result() for job in jobs]
    return tuple(np.concatenate(group) for group in zip(*outputs))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--devices", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--shard-batches", type=int, default=16)
    parser.add_argument("--resize-shorter", type=int, default=311)
    parser.add_argument("--flip", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.devices <= torch.cuda.device_count():
        parser.error("Requested GPUs do not match CUDA-visible devices")
    if args.resize_shorter < 288:
        parser.error("The resized short edge must cover the 288-pixel center crop")
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", message="Default grid_sample")
    torch.set_num_threads(4)
    torch.manual_seed(42)
    index_path = args.data / "validation-index.jsonl"
    rows = load_index(index_path)
    args.out.mkdir(parents=True, exist_ok=True)
    width = args.batch_size * args.shard_batches
    config = {"heads": list(HEADS), "dataset_index_sha256": sha256(index_path),
              "checkpoint_sha256": sha256(args.checkpoint), "torch": torch.__version__, "flip": args.flip,
              "gpu_names": [torch.cuda.get_device_name(i) for i in range(args.devices)],
              "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "batch_size": args.batch_size,
              "shard_size": width, "n": len(rows)}
    if args.resize_shorter != 311:
        config["resize_shorter"] = args.resize_shorter
    config_path = args.out / "config.json"
    if config_path.exists() and json.loads(config_path.read_text(encoding="utf-8")) != config:
        raise ValueError("Existing readout shards have a different configuration")
    save(config_path, config)
    weights = torch.load(args.checkpoint, map_location="cpu", weights_only=True)["model"]
    models = []
    for number in range(args.devices):
        device = torch.device(f"cuda:{number}")
        model = dynamic_deitS(**MODEL_CONFIG).eval().to(device)
        model.load_state_dict(weights, strict=True)
        models.append((model, device))
    del weights

    for start in range(0, len(rows), width):
        selected = rows[start:start + width]
        expected = np.asarray([row["validation_id"] for row in selected], dtype=np.int32)
        shard = args.out / f"shard-{start // width:03d}.npz"
        if not shard.is_file():
            paths = [args.data / row["relative_path"] for row in selected]
            batches = build_batches(paths, args.batch_size, args.resize_shorter)
            if args.flip:
                batches = [(indices, images.flip(-1)) for indices, images in batches]
            logits, top = process_shard(models, batches)
            staged = shard.with_suffix(".staged")
            with staged.open("wb") as output:
                np.savez(output, ids=expected, logits=logits, top=top)
            staged.replace(shard)
        with np.load(shard, allow_pickle=False) as data:
            np.testing.assert_array_equal(data["ids"], expected)
        print(f"READOUTS {start + len(selected)}/{len(rows)}", flush=True)
    save(args.out / "complete.json", {"n": len(rows), "shards": (len(rows) + width - 1) // width})


if __name__ == "__main__":
    main()
