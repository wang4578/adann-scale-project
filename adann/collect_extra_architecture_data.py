import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import tarfile
import warnings

import numpy as np
from PIL import Image, ImageOps
import torch

from collect_architecture_trace import initialize, score_heads
from evaluate_adaptive_readouts import read_json, write_json
from evaluate_full_second96 import load_index
from evaluate_learned_scale import build_batches, sha256
from evaluate_rgb_scale import forward
from evaluate_tight_views import previous_scheme
from evaluate_view_fusion import decide


EXTENSIONS = {".jpeg", ".jpg", ".png", ".webp", ".bmp"}
ORDER = ((311, False), (311, True), (288, False), (288, True))


def extract(archive, target):
    target.mkdir(parents=True, exist_ok=True)
    extracted = set()
    with tarfile.open(archive, "r:*") as source:
        for member in source:
            if not member.isfile():
                continue
            path = Path(member.name)
            if path.suffix.lower() not in EXTENSIONS or not path.parent.name.isdecimal():
                continue
            label = int(path.parent.name)
            if label >= 1000 or path.name.startswith("."):
                raise ValueError("An archive image has an invalid ImageNet class or name")
            valid = Path(str(label)) / path.name
            if valid in extracted:
                raise ValueError("Duplicate archive path")
            extracted.add(valid)
            output = target / valid
            if output.exists() and output.stat().st_size == member.size:
                continue
            output.parent.mkdir(parents=True, exist_ok=True)
            staged = output.with_suffix(".partial")
            with source.extractfile(member) as reader, staged.open("wb") as writer:
                shutil.copyfileobj(reader, writer)
            if staged.stat().st_size != member.size:
                raise ValueError(f"Incomplete archive member: {path}")
            staged.replace(output)
    if len(extracted) != 10000 or any(sum(item.parent.name == str(label) for item in extracted) != 10 for label in range(1000)):
        raise ValueError("Expected ten images per class in ImageNetV2")
    return sorted(extracted)


def descriptor(path):
    digest = sha256(path)
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("L").resize((9, 8), Image.Resampling.LANCZOS)
        values = np.asarray(image, dtype=np.int16)
    hashes = []
    for grid in (values, values[:, ::-1]):
        bits = (grid[:, 1:] >= grid[:, :-1]).astype(np.uint8).reshape(64)
        hashes.append(int.from_bytes(np.packbits(bits).tobytes(), byteorder="big"))
    return digest, hashes


def prepare(args):
    index = args.data / "validation-index.jsonl"
    rows = load_index(index)
    images = args.out / "images"
    paths = extract(args.archive, images)
    with ThreadPoolExecutor(max_workers=8) as pool:
        original = list(pool.map(descriptor, (args.data / row["relative_path"] for row in rows)))
        additional = list(pool.map(descriptor, (images / path for path in paths)))
    exact = {digest for digest, _ in original}
    signatures = [[] for _ in range(1000)]
    for row, (_, variants) in zip(rows, original, strict=True):
        signatures[row["class_index"]].extend(variants)
    kept, excluded = [], []
    for path, (digest, hashes) in zip(paths, additional, strict=True):
        label = int(path.parent.name)
        duplicate = digest in exact
        similar = min((fingerprint ^ other).bit_count() for fingerprint in hashes for other in signatures[label]) <= 4
        record = {"relative_path": f"images/{path.as_posix()}", "class_index": label, "sha256": digest}
        if duplicate or similar:
            excluded.append({**record, "exact": duplicate, "same_class_low_perceptual_distance": similar})
        else:
            kept.append(record)
    if len(kept) < 9500:
        raise ValueError("Unexpectedly high ImageNetV2 overlap")
    write_json(args.out / "training-index.json", kept)
    write_json(args.out / "deduplication.json", {"original_index_sha256": sha256(index),
                                               "archive_sha256": sha256(args.archive),
                                               "kept": len(kept), "excluded": excluded,
                                               "usage": "additional training only"})
    print(f"IMAGENET_V2_TRAIN {len(kept)} kept, {len(excluded)} excluded", flush=True)


def infer_shard(models, images, teacher):
    width = 64
    slices = [slice(start, min(start + width, len(images))) for start in range(0, len(images), width)]

    def run(model, device, section):
        collected = []
        for side, mirrored in ORDER:
            (_, x), = build_batches(images[section], width, resize_shorter=side)
            x = x.to(device)
            if mirrored:
                x = x.flip(-1)
            with torch.inference_mode():
                result = forward(model, x, 4, device)
                logits = score_heads(result).cpu()
                collected.append(logits)
                if len(collected) == 1:
                    memory = result["memory"].cpu()
                    positions = result["positions"].cpu()
        flat = torch.cat(collected, 1)
        with torch.inference_mode():
            posterior = decide(flat[:, teacher["heads"]], teacher)
        return {"views": flat.reshape(len(flat), 4, 6, 1000).numpy(), "teacher": posterior.numpy(),
                "memory": memory.numpy(), "positions": positions.numpy()}

    result = []
    for start in range(0, len(slices), len(models)):
        with ThreadPoolExecutor(max_workers=len(models)) as pool:
            tasks = [pool.submit(run, model, device, section)
                     for (model, device), section in zip(models, slices[start:start + len(models)])]
            result.extend(task.result() for task in tasks)
    return {key: np.concatenate([values[key] for values in result]) for key in result[0]}


def collect(args):
    rows = read_json(args.out / "training-index.json")
    teacher = previous_scheme(args.teacher)
    torch.set_num_threads(4)
    if not 1 <= args.devices <= torch.cuda.device_count():
        raise ValueError("CUDA-visible devices do not match the requested devices")
    config = {"n": len(rows), "width": 512, "order": [list(entry) for entry in ORDER], "usage": "fit_only",
              "index_sha256": sha256(args.out / "training-index.json"), "teacher_sha256": sha256(args.teacher),
              "checkpoint_sha256": sha256(args.checkpoint), "code_sha256": sha256(Path(__file__))}
    marker = args.out / "training-config.json"
    if marker.exists() and read_json(marker) != config:
        raise ValueError("Existing extra traces use a different teacher or index")
    write_json(marker, config)
    models = [(initialize(args.checkpoint, torch.device(f"cuda:{i}")), torch.device(f"cuda:{i}"))
              for i in range(args.devices)]
    for start in range(0, len(rows), config["width"]):
        section = rows[start:start + config["width"]]
        indices = np.arange(start, start + len(section), dtype=np.int32)
        path = args.out / f"training-{start // config['width']:03d}.npz"
        if not path.exists():
            images = [args.out / row["relative_path"] for row in section]
            evidence = infer_shard(models, images, teacher)
            staged = path.with_suffix(".staged")
            with staged.open("wb") as stream:
                np.savez(stream, ids=indices, **evidence)
            staged.replace(path)
        with np.load(path, allow_pickle=False) as source:
            np.testing.assert_array_equal(source["ids"], indices)
        print(f"EXTRA_TRAIN {start + len(section)}/{len(rows)}", flush=True)
    write_json(args.out / "training-complete.json", {"n": len(rows)})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("prepare", "collect"), required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--teacher", type=Path)
    parser.add_argument("--devices", type=int, default=2)
    args = parser.parse_args()
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", message="Default grid_sample")
    if args.phase == "prepare":
        prepare(args)
    else:
        collect(args)


if __name__ == "__main__":
    main()
