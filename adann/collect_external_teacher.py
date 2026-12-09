import argparse
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision.models import EfficientNet_V2_L_Weights, efficientnet_v2_l

from evaluate_adaptive_readouts import read_json, split_masks, write_json
from evaluate_full_second96 import load_index
from evaluate_learned_scale import sha256


def fitting_paths(data, extra):
    validation = load_index(data / "validation-index.jsonl")
    masks = split_masks(validation, data / "full_seen.txt")
    paths = [data / row["relative_path"] for row, keep in zip(validation, masks["fit"], strict=True) if keep]
    targets = [row["class_index"] for row, keep in zip(validation, masks["fit"], strict=True) if keep]
    rows = read_json(extra / "training-index.json")
    per_class = [[] for _ in range(1000)]
    for index, row in enumerate(rows):
        per_class[row["class_index"]].append(index)
    fit = sorted(i for group in per_class for i in sorted(group, key=lambda i: rows[i]["sha256"])[:-2])
    paths.extend([extra / rows[i]["relative_path"] for i in fit])
    targets.extend([rows[i]["class_index"] for i in fit])
    return paths, np.asarray(targets, dtype=np.int64)


def path_hash(paths):
    return hashlib.sha256("\n".join(path.as_posix() for path in paths).encode()).hexdigest()


class Images(Dataset):
    def __init__(self, paths, transform):
        self.paths = paths
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as file:
            return self.transform(file.convert("RGB"))


def main():
    parser = argparse.ArgumentParser()
    for name in ("data", "extra", "checkpoint", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=24)
    args = parser.parse_args()
    torch.set_num_threads(4)
    paths, targets = fitting_paths(args.data, args.extra)
    saved = read_json(args.extra / "training-config.json")
    checkpoint = sha256(args.checkpoint)
    if not checkpoint.startswith("59c71312") or saved["usage"] != "fit_only":
        raise ValueError("Unexpected teacher checkpoint or data partition")
    device = torch.device("cuda:0")
    net = efficientnet_v2_l(weights=None).eval()
    net.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True), strict=True)
    net.requires_grad_(False).to(device, memory_format=torch.channels_last)
    data = Images(paths, EfficientNet_V2_L_Weights.IMAGENET1K_V1.transforms())
    loader = DataLoader(data, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)
    outputs = []
    with torch.inference_mode(), torch.autocast("cuda"):
        for count, batch in enumerate(loader, start=1):
            inputs = batch.to(device, non_blocking=True, memory_format=torch.channels_last)
            outputs.append(net(inputs).float().cpu().numpy())
            if count % 20 == 0:
                print(f"EXTERNAL_TEACHER {min(count*args.batch_size, len(data))}/{len(data)}", flush=True)
    logits = np.concatenate(outputs)
    if logits.shape != (len(paths), 1000) or not np.isfinite(logits).all():
        raise ValueError("Invalid teacher scores")
    args.out.mkdir(parents=True, exist_ok=True)
    out = args.out / "fit-targets.npz"
    with out.with_suffix(".partial").open("wb") as stream:
        np.savez(stream, scores=logits.astype(np.float16), labels=targets)
    out.with_suffix(".partial").replace(out)
    write_json(args.out / "fit-targets.json", {"partition": "fit_only", "count": len(paths), "model": "efficientnet_v2_l",
                                              "checkpoint_sha256": checkpoint, "order_sha256": path_hash(paths),
                                              "target_sha256": sha256(out),
                                              "fit_top1": float(np.mean(logits.argmax(1) == targets) * 100)})


if __name__ == "__main__":
    main()
