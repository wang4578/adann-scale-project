import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, replace
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import warnings

import numpy as np
from PIL import Image
import torch
from torchvision import transforms

ADANN = Path(__file__).resolve().parent
REPO = ADANN.parent
WORKSPACE = REPO.parent
sys.path.insert(0, str(ADANN))
sys.path.insert(0, str(ADANN / "models"))
from models.dynamic_deitS import dynamic_deitS
from models.rgb_scale import RGBScaleDeiTS, ScaleConfig

MODEL_CONFIG = dict(
    seq_len=4, feature_in_chans=384, recover_n=5, remaining_blocks=4,
    glance_input_size=112, glance_net_depth=12, glance_net_mlp_ratio=4,
    glance_net_drop_path=0.1, focus_patch_size=112, focus_net_reg_size=160,
    focus_net_depth=12, focus_net_mlp_ratio=4, focus_net_drop_path=0.1,
    multi_cls_drop_path=0.1, policy_net_hidden_chans=128,
    policy_net_kernel_size=3, num_classes=1000,
)


def sha256(path):
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def command(args):
    try:
        return subprocess.check_output(args, text=True, encoding="utf-8", stderr=subprocess.STDOUT).strip()
    except (OSError, subprocess.CalledProcessError) as error:
        return str(error)


def select_samples(index_path, count, seed):
    by_class = defaultdict(lambda: {"small": [], "large": []})
    with Path(index_path).open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            area = row["largest_box_area_ratio_288"]
            group = "small" if 0 < area <= 0.10 else "large" if area >= 0.40 else None
            if group:
                by_class[row["class_index"]][group].append(row)
    common = sorted(c for c, groups in by_class.items() if all(groups.values()))
    if count > len(common):
        raise ValueError(f"Requested {count} classes, only {len(common)} have both groups")
    rng = np.random.default_rng(seed)
    classes = sorted(rng.choice(common, count, replace=False).tolist())
    selected = []
    for class_index in classes:
        for group in ("small", "large"):
            candidates = sorted(by_class[class_index][group], key=lambda row: row["filename"])
            row = dict(candidates[int(rng.integers(len(candidates)))])
            row["group"] = group
            selected.append(row)
    selected = [selected[int(i)] for i in rng.permutation(len(selected))]
    if len({row["filename"] for row in selected}) != 2 * count:
        raise RuntimeError("Sample manifest contains duplicates")
    return selected, classes, len(common)


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def forward(model, images, steps, device):
    with torch.inference_mode(), torch.autocast("cuda", enabled=device.type == "cuda"):
        return model(images, seq_l=steps)


def tensors_to_check(output):
    return [tensor.detach().cpu() for key in ("x_glance", "x_focus", "actions") for tensor in output[key]]


def verify_equivalence(checkpoint, images, steps, device, config):
    base = dynamic_deitS(**MODEL_CONFIG).to(device).eval()
    base.load_state_dict(checkpoint, strict=True)
    original_keys = set(base.state_dict())
    reference = tensors_to_check(forward(base, images, steps, device))
    del base
    if device.type == "cuda":
        torch.cuda.empty_cache()
    model = RGBScaleDeiTS(scale_mode="fixed", scale_config=config, **MODEL_CONFIG).to(device).eval()
    load = model.load_state_dict(checkpoint, strict=True)
    if original_keys != set(model.state_dict()):
        raise RuntimeError("Checkpoint key set changed")
    comparisons = {}
    for mode in ("fixed", "rgb"):
        model.scale_mode = mode
        model.scale_config = config if mode == "fixed" else replace(config, sides=(112,))
        actual = tensors_to_check(forward(model, images, steps, device))
        equal = len(actual) == len(reference) and all(torch.equal(a, b) for a, b in zip(actual, reference))
        comparisons[mode if mode == "fixed" else "rgb_112_only"] = equal
        if not equal:
            errors = [float((a.float() - b.float()).abs().max()) for a, b in zip(actual, reference)]
            raise RuntimeError(f"Baseline equivalence failed for {mode}: {errors}")
    model.scale_config = config
    return model, {"strict_load": str(load), "identical_state_dict_keys": True, "bitwise_equal_logits_and_actions": comparisons}


def pair_stats(reference, candidate, rows, stages, seed):
    result = {}
    for group in ("small", "large", "overall"):
        indices = np.array([i for i, row in enumerate(rows) if group == "overall" or row["group"] == group])
        labels = np.array([rows[i]["class_index"] for i in indices])
        groups = defaultdict(list)
        for local, index in enumerate(indices):
            groups[rows[index]["class_index"]].append(local)
        result[group] = {}
        for stage, name in enumerate(stages):
            before = reference[indices, stage, 0] == labels
            after = candidate[indices, stage, 0] == labels
            corrected = int(np.sum(~before & after))
            regressed = int(np.sum(before & ~after))
            differences = after.astype(float) - before.astype(float)
            class_means = np.array([differences[ix].mean() for ix in groups.values()])
            rng = np.random.default_rng(seed)
            draws = rng.integers(len(class_means), size=(10000, len(class_means)))
            interval = np.percentile(class_means[draws].mean(1) * 100, [2.5, 97.5]).tolist()
            discordant = corrected + regressed
            pvalue = min(1.0, 2 * sum(math.comb(discordant, k) for k in range(min(corrected, regressed) + 1)) / (2 ** discordant)) if discordant else 1.0
            result[group][name] = {
                "samples": len(indices), "corrected": corrected, "regressed": regressed,
                "delta_top1_pp": float(differences.mean() * 100),
                "paired_class_bootstrap95_pp": interval,
                "mcnemar_exact_two_sided_p": pvalue,
            }
    return result


def stage_metrics(predictions, rows, stages):
    result = {}
    for group in ("small", "large", "overall"):
        indices = np.array([i for i, row in enumerate(rows) if group == "overall" or row["group"] == group])
        labels = np.array([rows[i]["class_index"] for i in indices])
        result[group] = {
            name: {
                "samples": len(indices),
                "correct_top1": int(np.sum(predictions[indices, stage, 0] == labels)),
                "top1": float(np.mean(predictions[indices, stage, 0] == labels) * 100),
                "top5": float(np.mean(np.any(predictions[indices, stage] == labels[:, None], axis=1)) * 100),
            }
            for stage, name in enumerate(stages)
        }
    return result


def profile_rgb(model, images, steps, device, output):
    try:
        model.scale_mode = "rgb"
        activities = [torch.profiler.ProfilerActivity.CPU]
        if device.type == "cuda":
            activities.append(torch.profiler.ProfilerActivity.CUDA)
        sync(device)
        with torch.profiler.profile(activities=activities) as profile:
            forward(model, images, steps, device)
            sync(device)
        events = profile.key_averages()
        cpu = events.table(sort_by="self_cpu_time_total", row_limit=25)
        try:
            gpu = events.table(sort_by="self_device_time_total", row_limit=25)
        except (AttributeError, KeyError):
            gpu = "GPU sorted table unavailable"
        (output / "profiler.txt").write_text("One unreported RGB batch\n" + cpu + "\n" + gpu, encoding="utf-8")
        return {"status": "recorded", "file": "profiler.txt", "scope": "one RGB forward outside reported measurements"}
    except Exception as error:
        (output / "profiler.txt").write_text(repr(error), encoding="utf-8")
        return {"status": "unavailable", "reason": repr(error)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--group-size", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--timing-repeats", type=int, default=5)
    parser.add_argument("--methods", nargs="+", choices=("fixed", "rgb", "random"), default=["fixed", "rgb", "random"])
    parser.add_argument("--data-root", type=Path, default=WORKSPACE / "data" / "imagenet")
    parser.add_argument("--selection", type=Path, help="Reuse the archived image selection and check image hashes")
    parser.add_argument("--checkpoint", type=Path, default=WORKSPACE / "AdaptiveNN_ckpt.pth")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.smoke:
        args.group_size, args.timing_repeats = 4, 1
    if not 1 <= args.steps <= 4 or min(args.group_size, args.batch_size, args.timing_repeats) < 1:
        parser.error("steps must be 1..4 and sizes/repeats must be positive")
    if len(set(args.methods)) != len(args.methods) or "fixed" not in args.methods:
        parser.error("methods must be unique and include fixed")
    output = args.output or REPO / "experiments" / "rgb_scale_pilot" / f"{'smoke' if args.smoke else 'run'}-seed{args.seed}-n{args.group_size}"
    output.mkdir(parents=True, exist_ok=True)
    if (output / "metrics.json").exists():
        raise FileExistsError("Completed output already exists; choose a new --output directory")
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", message="Default grid_sample")
    torch.manual_seed(args.seed)
    torch.set_num_threads(6)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else torch.device(args.device)
    config = ScaleConfig()
    if args.selection:
        manifest = json.loads(args.selection.read_bytes())
        rows, classes = manifest["rows"], manifest["classes"]
        expected = {(label, group) for label in classes for group in ("small", "large")}
        observed = {(row["class_index"], row["group"]) for row in rows}
        if len(classes) != args.group_size or len(rows) != 2 * len(classes) or observed != expected:
            raise ValueError("The selection must have one small and one large image per subject class")
        if len({row["filename"] for row in rows}) != len(rows):
            raise ValueError("The archived image selection contains duplicates")
        for row in rows:
            image = args.data_root / row["relative_path"]
            if sha256(image) != row["sha256"]:
                raise ValueError(f"The archived image hash differs for {row['filename']}")
    else:
        rows, classes, common_count = select_samples(args.data_root / "validation-index.jsonl", args.group_size, args.seed)
        manifest = {
            "seed": args.seed, "classes": classes, "available_common_classes": common_count,
            "small_definition": "0 < largest_box_area_ratio_288 <= 0.10",
            "large_definition": "largest_box_area_ratio_288 >= 0.40",
            "sampling": "same randomly sampled classes, one filename-sorted random image per class per group, then shuffle",
            "rows": rows,
        }
    save(output / "selection.json", manifest)
    protocol = {
        "selection_sha256": sha256(output / "selection.json"),
        "scale_config": asdict(config), "model_config": MODEL_CONFIG,
        "args": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "checkpoint_sha256": sha256(args.checkpoint),
        "data_root": str(args.data_root.resolve()), "output": str(output.resolve()),
        "code_sha256": {str(path.relative_to(REPO)): sha256(path) for path in (Path(__file__), ADANN / "models" / "rgb_scale.py", ADANN / "models" / "dynamic_deitS.py")},
        "git_commit": command(["git", "-C", str(REPO), "rev-parse", "HEAD"]),
        "git_status": command(["git", "-C", str(REPO), "status", "--short"]),
        "gpu_initial_load": command(["nvidia-smi", "--query-gpu=name,memory.total,memory.used,utilization.gpu", "--format=csv,noheader"]),
        "cpu_logical_count": os.cpu_count(), "torch": torch.__version__,
        "device": str(device), "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "precision": "CUDA float16 autocast" if device.type == "cuda" else "float32",
        "timing_scope": "synchronized full forward including selector, trace creation and auxiliary full-image branch; excludes image decode, H2D and CPU trace copies",
        "timing_unit": "amortized batch-forward milliseconds per image, not single-image latency",
        "fixed_timing_note": "fixed uses the verified-equivalent subclass with crop tracing, not bare upstream timing",
        "bootstrap": "10000 paired resamples of class clusters, seed fixed, preserve small/large class pairing",
        "training": "none", "ground_truth_use": "sample grouping and metrics only, never passed to model",
    }
    save(output / "protocol.json", protocol)
    transform = transforms.Compose([
        transforms.Resize(311, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(288), transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])
    decoded_at = time.perf_counter()
    batches = []
    for start in range(0, len(rows), args.batch_size):
        images = []
        for row in rows[start:start + args.batch_size]:
            with Image.open(args.data_root / row["relative_path"]) as image:
                images.append(transform(image.convert("RGB")))
        batches.append((start, torch.stack(images)))
    decode_seconds = time.perf_counter() - decoded_at
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)["model"]
    verification_images = batches[0][1][:2].to(device)
    if len(verification_images) < 2:
        verification_images = torch.cat([batch[1] for batch in batches])[:2].to(device)
    model, equivalence = verify_equivalence(checkpoint, verification_images, args.steps, device, config)
    save(output / "equivalence.json", equivalence)
    del checkpoint
    for mode in args.methods:
        model.scale_mode = mode
        model.reset_scale_seed(args.seed)
        for _ in range(2):
            forward(model, verification_images, args.steps, device)
    profiling = profile_rgb(model, batches[0][1].to(device), args.steps, device, output)
    stages = ["glance"] + [f"focus_{step + 1}" for step in range(args.steps)]
    predictions = {}
    records = {mode: [] for mode in args.methods}
    timing = {mode: [] for mode in args.methods}
    consistency = {mode: [] for mode in args.methods}
    for repetition in range(args.timing_repeats):
        current = {mode: np.empty((len(rows), len(stages), 5), dtype=np.int64) for mode in args.methods}
        durations = dict.fromkeys(args.methods, 0.0)
        model.reset_scale_seed(args.seed)
        pass_at = time.perf_counter()
        for batch_index, (start, cpu_images) in enumerate(batches):
            images = cpu_images.to(device)
            offset = (batch_index + repetition) % len(args.methods)
            order = args.methods[offset:] + args.methods[:offset]
            for mode in order:
                model.scale_mode = mode
                sync(device)
                at = time.perf_counter()
                result = forward(model, images, args.steps, device)
                sync(device)
                durations[mode] += time.perf_counter() - at
                heads = result["x_glance"] + result["x_focus"]
                if not all(bool(torch.isfinite(head).all()) for head in heads):
                    raise RuntimeError(f"Non-finite classifier output: {mode}, repetition {repetition + 1}")
                top5 = torch.stack([x.topk(5, dim=1).indices for x in heads], dim=1).cpu().numpy()
                current[mode][start:start + len(images)] = top5
                if repetition == 0:
                    actions = [x.float().cpu().tolist() for x in result["actions"]]
                    traces = [{key: value.cpu().tolist() for key, value in step.items()} for step in result["crop_trace"]]
                    for local, row in enumerate(rows[start:start + len(images)]):
                        records[mode].append({
                            "filename": row["filename"], "class_index": row["class_index"], "group": row["group"],
                            "largest_box_area_ratio_288": row["largest_box_area_ratio_288"],
                            "top5": {stage: top5[local, i].tolist() for i, stage in enumerate(stages)},
                            "actions_yx": [step[local] for step in actions],
                            "crop_trace": [{key: value[local] for key, value in step.items()} for step in traces],
                        })
            print("PROGRESS", repetition + 1, start + len(images), "/", len(rows), flush=True)
        if repetition == 0:
            first_pass_seconds = time.perf_counter() - pass_at
            predictions = current
        for mode in args.methods:
            timing[mode].append(durations[mode] * 1000 / len(rows))
            consistency[mode].append({
                "repetition": repetition + 1, "top5_sha256": hashlib.sha256(current[mode].tobytes()).hexdigest(),
                "top1_changes_from_first": int(np.sum(current[mode][:, :, 0] != predictions[mode][:, :, 0])),
            })
    metrics = {
        "protocol_sha256": sha256(output / "protocol.json"), "samples_per_method": len(rows), "failures": 0,
        "stages": stages, "equivalence": equivalence, "profile": profiling,
        "decode_seconds": decode_seconds, "first_pass_wall_seconds": first_pass_seconds,
        "decode_plus_first_pass_work_seconds": decode_seconds + first_pass_seconds,
        "methods": {}, "paired_vs_fixed": {}, "parity_vs_fixed": {},
    }
    for mode in args.methods:
        if len(records[mode]) != len(rows) or len({record["filename"] for record in records[mode]}) != len(rows):
            raise RuntimeError(f"Output coverage failure: {mode}")
        metrics["methods"][mode] = stage_metrics(predictions[mode], rows, stages)
        metrics["methods"][mode]["timing"] = {
            "forward_ms_per_image": timing[mode], "median": float(np.median(timing[mode])),
            "min": min(timing[mode]), "max": max(timing[mode]), "repetitions": args.timing_repeats,
        }
        metrics["methods"][mode]["prediction_consistency"] = consistency[mode]
        histograms = {}
        for group in ("small", "large", "overall"):
            selected_records = [row for row in records[mode] if group == "overall" or row["group"] == group]
            histograms[group] = [{
                "sides": dict(Counter(str(int(row["crop_trace"][step]["side"])) for row in selected_records)),
                "side160_feasible_fraction": float(np.mean([row["crop_trace"][step]["feasible"][config.sides.index(160)] for row in selected_records])),
            } for step in range(args.steps)]
        metrics["methods"][mode]["scale_selection"] = histograms
        save(output / f"predictions-{mode}.json", records[mode])
        if mode != "fixed":
            metrics["paired_vs_fixed"][mode] = pair_stats(predictions["fixed"], predictions[mode], rows, stages, args.seed)
            metrics["parity_vs_fixed"][mode] = {
                "glance_top5_equal": bool(np.array_equal(predictions["fixed"][:, 0], predictions[mode][:, 0])),
                "first_actions_equal": all(a["actions_yx"][0] == b["actions_yx"][0] for a, b in zip(records["fixed"], records[mode])),
            }
    if not all(value["glance_top5_equal"] and value["first_actions_equal"] for value in metrics["parity_vs_fixed"].values()):
        raise RuntimeError("Glance or first actor parity failed")
    save(output / "metrics.json", metrics)
    print("COMPLETE", str(output), flush=True)


if __name__ == "__main__":
    main()
