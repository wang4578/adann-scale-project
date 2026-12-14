import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import os
from pathlib import Path
import warnings

import numpy as np
import torch

from evaluate_learned_scale import FirstScaleDeiTS, build_batches, paired_class_stats, save, sha256
from evaluate_rgb_scale import MODEL_CONFIG, forward
from models.dynamic_deitS import dynamic_deitS


STAGES = ("glance", "focus1", "focus2", "focus3", "focus4")
FIELDS = ("filename", "wnid", "label", "previously_used", "second_x", "second_y", *(
    f"{method}_{stage}_{stat}"
    for method in ("fixed", "second96") for stage in STAGES for stat in ("prediction", "top5")
))


class SecondOnly96(FirstScaleDeiTS):
    def __init__(self):
        super().__init__()
        self.use_second96 = False

    def get_img_patches(self, images, actions, patch_size, image_size):
        if self.use_second96 and len(self.crop_trace) == 1:
            self.fine_second = 96
            try:
                return self.get_fine_second_patch(images, actions, patch_size, image_size)
            finally:
                self.fine_second = None
        return super().get_img_patches(images, actions, patch_size, image_size)


def used_names(manifests, lists):
    names = set()
    for path in manifests:
        with path.open(encoding="utf-8-sig", newline="") as source:
            names.update(row["filename"] for row in csv.DictReader(source))
    for path in lists:
        names.update(path.read_text(encoding="utf-8-sig").splitlines())
    return names


def load_index(path):
    with path.open(encoding="utf-8") as source:
        rows = sorted((json.loads(line) for line in source), key=lambda row: row["validation_id"])
    if len(rows) != 50000 or len({row["filename"] for row in rows}) != len(rows):
        raise ValueError("Expected the original 50,000 distinct ImageNet validation samples")
    classes = {name: i for i, name in enumerate(sorted({row["wnid"] for row in rows}))}
    if (len(classes) != 1000 or set(Counter(row["wnid"] for row in rows).values()) != {50}
            or any(classes[row["wnid"]] != row["class_index"] for row in rows)):
        raise ValueError("ImageNet validation classes or checkpoint class indices do not match")
    return rows


def predict_batch(model, images, labels, device, verify):
    images = images.to(device)
    labels = torch.as_tensor(labels, device=device)
    model.use_second96 = False
    baseline = forward(model, images, 4, device)
    if verify is not None:
        original = forward(verify, images[:4], 4, device)
        clean = forward(model, images[:4], 4, device)
        assert all(torch.equal(p, q) for field in ("x_glance", "x_focus", "actions") for p, q in zip(original[field], clean[field]))
    model.use_second96 = True
    changed = forward(model, images, 4, device)
    assert all(torch.equal(a, b) for a, b in zip(baseline["actions"][:2], changed["actions"][:2]))
    assert torch.equal(baseline["x_glance"][0], changed["x_glance"][0])
    assert torch.equal(baseline["x_focus"][0], changed["x_focus"][0])
    assert all((entry["side"] == 112).all().item() for entry in baseline["crop_trace"])
    assert [int(entry["side"][0]) for entry in changed["crop_trace"]] == [112, 96, 112, 112]
    assert all((entry["side"] == side).all().item() for entry, side in zip(changed["crop_trace"], (112, 96, 112, 112)))

    center = baseline["crop_trace"][1]["center_xy"]
    columns = [center[:, axis].cpu().numpy() for axis in (0, 1)]
    for output in (baseline, changed):
        for logits in (*output["x_glance"], *output["x_focus"]):
            assert bool(torch.isfinite(logits).all())
            top = logits.topk(5, dim=1).indices
            columns.extend((top[:, 0].cpu().numpy(), (top == labels[:, None]).any(1).int().cpu().numpy()))
    return columns


def verify_shard(path, expected):
    with path.open(encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        if tuple(reader.fieldnames or ()) != FIELDS:
            raise ValueError(f"Unexpected fields in {path}")
        rows = list(reader)
    if [(row["filename"], row["wnid"], int(row["label"])) for row in rows] != [
        (row["filename"], row["wnid"], row["class_index"]) for row in expected
    ]:
        raise ValueError(f"Unexpected samples in {path}")
    return rows


def predict_shard(models, batches, labels, verify):
    def run_partition(model, device, partition, official):
        outputs = []
        for indices, images in partition:
            columns = predict_batch(model, images, labels[indices], device, official)
            official = None
            outputs.extend(zip(indices, zip(*columns)))
        return outputs

    n = min(len(models), len(batches))
    cuts = np.linspace(0, len(batches), n + 1, dtype=int)
    if n == 1:
        model, device = models[0]
        return run_partition(model, device, batches, verify)
    with ThreadPoolExecutor(max_workers=n) as executor:
        jobs = [executor.submit(run_partition, model, device, batches[lo:hi], verify if i == 0 else None)
                for i, ((model, device), lo, hi) in enumerate(zip(models, cuts, cuts[1:]))]
        return [result for job in jobs for result in job.result()]


def summarize(rows, config, out):
    labels = np.asarray([int(row["label"]) for row in rows])
    wnids = np.asarray([row["wnid"] for row in rows])
    unseen = np.asarray([row["previously_used"] == "0" for row in rows])
    result = {"config": config, "evaluated": len(rows), "previously_used": int((~unseen).sum()), "groups": {}}
    writer_target = out / "predictions.csv"
    pending = writer_target.with_suffix(".staged")
    with pending.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    pending.replace(writer_target)

    for name, mask in (("all", np.ones(len(rows), dtype=bool)), ("unseen", unseen)):
        stages = {}
        for stage in STAGES:
            correct = {}
            top5 = {}
            for method in ("fixed", "second96"):
                correct[method] = np.asarray([int(row[f"{method}_{stage}_prediction"]) for row in rows]) == labels
                top5[method] = np.asarray([int(row[f"{method}_{stage}_top5"]) for row in rows])
            a, b = correct["fixed"], correct["second96"]
            stage_result = {"fixed_correct": int(a[mask].sum()), "second96_correct": int(b[mask].sum()),
                            "fixed_top1_pct": float(100 * a[mask].mean()), "second96_top1_pct": float(100 * b[mask].mean()),
                            "fixed_top5_pct": float(100 * top5["fixed"][mask].mean()),
                            "second96_top5_pct": float(100 * top5["second96"][mask].mean()),
                            "delta_pp": float(100 * (b[mask].mean() - a[mask].mean()))}
            if stage in ("focus2", "focus4"):
                stage_result.update(paired_class_stats(a[mask], b[mask], wnids[mask]))
            stages[stage] = stage_result
        result["groups"][name] = {"n": int(mask.sum()), "stages": stages}
    save(out / "metrics.json", result)
    print("COMPLETE", json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seen-manifest", type=Path, action="append", default=[])
    parser.add_argument("--seen-list", type=Path, action="append", default=[])
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--shard-batches", type=int, default=16)
    parser.add_argument("--devices", type=int, default=1)
    args = parser.parse_args()
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", message="Default grid_sample")
    torch.set_num_threads(4)
    torch.manual_seed(42)
    data_index = args.data / "validation-index.jsonl"
    rows = load_index(data_index)
    previous = used_names(args.seen_manifest, args.seen_list)
    device = torch.device("cuda:0")
    if not 1 <= args.devices <= torch.cuda.device_count():
        parser.error("Requested GPU count exceeds the visible CUDA devices")
    width = args.batch_size * args.shard_batches
    args.out.mkdir(parents=True, exist_ok=True)
    config = {"checkpoint_sha256": sha256(args.checkpoint), "index_sha256": sha256(data_index),
              "seen_manifests_sha256": [sha256(path) for path in args.seen_manifest],
              "seen_lists_sha256": [sha256(path) for path in args.seen_list], "batch_size": args.batch_size,
              "shard_size": width, "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0),
              "gpu_devices": [torch.cuda.get_device_name(index) for index in range(args.devices)],
              "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
              "baseline_sides": [112, 112, 112, 112], "test_sides": [112, 96, 112, 112]}
    config_path = args.out / "run_config.json"
    if config_path.exists():
        if json.loads(config_path.read_text(encoding="utf-8")) != config:
            raise ValueError("The existing shards were computed for a different run configuration")
    else:
        save(config_path, config)
    print(f"FULL {len(rows)} UNSEEN {sum(row['filename'] not in previous for row in rows)}", flush=True)

    weights = torch.load(args.checkpoint, map_location="cpu", weights_only=True)["model"]
    models = []
    for index in range(args.devices):
        cuda = torch.device(f"cuda:{index}")
        model = SecondOnly96().eval().to(cuda)
        model.load_state_dict(weights, strict=True)
        models.append((model, cuda))
    verify = dynamic_deitS(**MODEL_CONFIG).eval().to(device)
    verify.load_state_dict(weights, strict=True)
    del weights
    collected = []
    for start in range(0, len(rows), width):
        selected = rows[start:start + width]
        shard = args.out / f"shard-{start // width:03d}.csv"
        if not shard.exists():
            batches = build_batches([args.data / row["relative_path"] for row in selected], args.batch_size)
            labels = np.array([row["class_index"] for row in selected], dtype=np.int64)
            with shard.with_suffix(".staged").open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(FIELDS)
                for index, payload in predict_shard(models, batches, labels, verify):
                    row = selected[index]
                    writer.writerow((row["filename"], row["wnid"], row["class_index"], int(row["filename"] in previous), *payload))
                verify = None
            shard.with_suffix(".staged").replace(shard)
        collected.extend(verify_shard(shard, selected))
        print(f"CHECKED {len(collected)}/{len(rows)}", flush=True)
    summarize(collected, config, args.out)


if __name__ == "__main__":
    main()
