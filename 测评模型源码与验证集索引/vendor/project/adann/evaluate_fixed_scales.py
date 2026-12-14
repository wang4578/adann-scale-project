import argparse
from collections import Counter
import json
from pathlib import Path
import shutil
import time
import warnings

import numpy as np
from PIL import Image
import torch
from torchvision import transforms

from evaluate_rgb_scale import MODEL_CONFIG, REPO, WORKSPACE, command, forward, pair_stats, save, sha256, stage_metrics, sync, tensors_to_check
from models.dynamic_deitS import dynamic_deitS
from models.fixed_scale import FixedWindowDeiTS

METHODS = {
    "fixed80": (80, "pad"),
    "fixed112": (112, "pad"),
    "fixed160": (160, "pad"),
    "legal160": (160, "fallback"),
}


def verify_model(checkpoint, images, steps, device):
    original = dynamic_deitS(**MODEL_CONFIG).to(device).eval()
    original.load_state_dict(checkpoint, strict=True)
    reference = tensors_to_check(forward(original, images, steps, device))
    keys = set(original.state_dict())
    del original
    if device.type == "cuda":
        torch.cuda.empty_cache()
    model = FixedWindowDeiTS(window_side=112, **MODEL_CONFIG).to(device).eval()
    load = model.load_state_dict(checkpoint, strict=True)
    actual = tensors_to_check(forward(model, images, steps, device))
    if keys != set(model.state_dict()) or any(not torch.equal(a, b) for a, b in zip(reference, actual)):
        raise RuntimeError("Fixed112 differs from upstream")
    return model, {"strict_load": str(load), "state_dict_keys_equal": True, "original_fixed112_logits_and_actions_bitwise_equal": True}


def arrays_from_records(records, stages):
    return np.array([[row["top5"][stage] for stage in stages] for row in records], dtype=np.int64)


def diagnose_first_step(predictions, rgb_records, rows, baseline_records):
    output = {}
    choices = np.array([int(row["crop_trace"][0]["side"]) for row in rgb_records])
    feasible160 = np.array([row["crop_trace"][0]["feasible"][2] for row in baseline_records])
    rgb = arrays_from_records(rgb_records, ["focus_1"])[:, 0, 0]
    mismatch = []
    for i, side in enumerate(choices):
        expected = predictions[f"fixed{side}"][i, 1]
        actual = np.array(rgb_records[i]["top5"]["focus_1"])
        if not np.array_equal(expected, actual):
            mismatch.append(rows[i]["filename"])
    if mismatch:
        raise RuntimeError(f"First-step RGB/fixed-size predictions differ: {mismatch[:5]}")
    for group in ("small", "large", "overall"):
        mask = np.array([group == "overall" or row["group"] == group for row in rows])
        labels = np.array([row["class_index"] for row in rows])
        correct = np.stack([predictions[f"fixed{s}"][:, 1, 0] == labels for s in (80, 112, 160)], axis=1)
        valid = np.stack((np.ones(len(rows), dtype=bool), np.ones(len(rows), dtype=bool), feasible160), axis=1)
        any_correct = (correct & valid).any(1)
        rgb_correct = rgb == labels
        base_correct = correct[:, 1]
        output[group] = {
            "samples": int(mask.sum()),
            "rgb_correct": int((mask & rgb_correct).sum()),
            "fixed112_correct": int((mask & base_correct).sum()),
            "available_scale_oracle_correct": int((mask & any_correct).sum()),
            "rgb_missed_available_correct_scale": int((mask & any_correct & ~rgb_correct).sum()),
            "all_available_scales_wrong": int((mask & ~any_correct).sum()),
            "rgb_broke_correct112": int((mask & base_correct & ~rgb_correct).sum()),
            "rgb_corrected_wrong112": int((mask & ~base_correct & rgb_correct).sum()),
            "correct_scale_alternatives_when_rgb_wrong": {
                str(side): int((mask & ~rgb_correct & correct[:, j] & valid[:, j]).sum())
                for j, side in enumerate((80, 112, 160))
            },
        }
    return {
        "first_step_selected_scale_top5_matches_fixed_counterfactual": True,
        "scope": "First fixation only: identical initial state and center, legal candidates only. Oracle uses labels offline and is not a deployable method or achieved accuracy.",
        "groups": output,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--previous-run", type=Path, default=REPO / "experiments/rgb_scale_pilot/run-seed42-n300")
    parser.add_argument("--data-root", type=Path, default=WORKSPACE / "data/imagenet")
    parser.add_argument("--checkpoint", type=Path, default=WORKSPACE / "AdaptiveNN_ckpt.pth")
    parser.add_argument("--output", type=Path, default=REPO / "experiments/fixed_scale_ablation/run-same600")
    parser.add_argument("--timing-repeats", type=int, default=5)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    args = parser.parse_args()
    if args.timing_repeats < 1:
        parser.error("timing repeats must be positive")
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", message="Default grid_sample")
    torch.set_num_threads(6)
    torch.manual_seed(42)
    previous = args.previous_run
    previous_protocol = json.loads((previous / "protocol.json").read_text())
    selection = json.loads((previous / "selection.json").read_text())
    rows = selection["rows"]
    stages = ["glance", "focus_1", "focus_2"]
    if previous_protocol["args"]["steps"] != 2 or len(rows) != 600:
        raise ValueError("This ablation requires the original two-fixation 600-image pilot")
    if sha256(previous / "selection.json") != previous_protocol["selection_sha256"]:
        raise RuntimeError("Prior sample manifest changed")
    if sha256(args.checkpoint) != previous_protocol["checkpoint_sha256"]:
        raise RuntimeError("Checkpoint changed")
    for name, digest in previous_protocol["code_sha256"].items():
        if sha256(REPO / name) != digest:
            raise RuntimeError(f"Prior evaluated source changed: {name}")
    old = {mode: json.loads((previous / f"predictions-{mode}.json").read_text()) for mode in ("fixed", "rgb", "random")}
    for mode, records in old.items():
        if [r["filename"] for r in records] != [r["filename"] for r in rows]:
            raise RuntimeError(f"Prior predictions do not match manifest: {mode}")
    batch_size = previous_protocol["args"]["batch_size"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else torch.device(args.device)
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    if (output / "metrics.json").exists():
        raise FileExistsError("Output completed already, choose a new --output")
    shutil.copyfile(previous / "selection.json", output / "selection.json")
    protocol = {
        "previous_run": str(previous.resolve()),
        "selection_sha256": sha256(output / "selection.json"),
        "checkpoint_sha256": sha256(args.checkpoint),
        "steps": 2, "batch_size": batch_size, "timing_repeats": args.timing_repeats,
        "methods": METHODS, "preprocessing": previous_protocol["model_config"],
        "boundary_policy": "Keep original actor center. fixed160 uses original grid_sample zero padding in normalized space when outside; legal160 uses112 if160 cannot fit. No center clamping.",
        "comparison_plan": "Full600 two-step results, common first-step160-feasible subset, and offline first-step selector regret using legal candidates. No score tuning.",
        "padding_value": "Zero in ImageNet-normalized image space, corresponding to ImageNet mean RGB; context also uses zero padding.",
        "location_scope": "All first-step actor positions equal. Later trajectories can differ with updated state.",
        "timing_scope": previous_protocol["timing_scope"],
        "device": str(device), "torch": torch.__version__,
        "gpu_initial_load": command(["nvidia-smi", "--query-gpu=name,memory.used,utilization.gpu", "--format=csv,noheader"]),
        "code_sha256": {
            str(path.relative_to(REPO)): sha256(path)
            for path in (Path(__file__), REPO / "adann/models/fixed_scale.py", REPO / "adann/models/rgb_scale.py", REPO / "adann/models/dynamic_deitS.py", REPO / "adann/evaluate_rgb_scale.py")
        },
        "git_commit": command(["git", "-C", str(REPO), "rev-parse", "HEAD"]),
    }
    save(output / "protocol.json", protocol)
    transform = transforms.Compose([
        transforms.Resize(311, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(288), transforms.ToTensor(),
        transforms.Normalize((0.485, .456, .406), (.229, .224, .225)),
    ])
    started = time.perf_counter()
    batches = []
    for start in range(0, len(rows), batch_size):
        images = []
        for row in rows[start:start + batch_size]:
            with Image.open(args.data_root / row["relative_path"]) as image:
                images.append(transform(image.convert("RGB")))
        batches.append((start, torch.stack(images)))
    decode_seconds = time.perf_counter() - started
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)["model"]
    model, equivalence = verify_model(checkpoint, batches[0][1][:2].to(device), 2, device)
    del checkpoint
    save(output / "equivalence.json", equivalence)
    for side, border in METHODS.values():
        model.window_side, model.border_policy = side, border
        for _ in range(2):
            forward(model, batches[0][1].to(device), 2, device)
    recorded = {mode: [] for mode in METHODS}
    timing = {mode: [] for mode in METHODS}
    consistency = {mode: [] for mode in METHODS}
    first = None
    modes = list(METHODS)
    for repetition in range(args.timing_repeats):
        current = {mode: np.empty((len(rows), 3, 5), dtype=np.int64) for mode in modes}
        durations = dict.fromkeys(modes, 0.0)
        for batch_index, (start, cpu_images) in enumerate(batches):
            images = cpu_images.to(device)
            offset = (batch_index + repetition) % len(modes)
            for mode in modes[offset:] + modes[:offset]:
                model.window_side, model.border_policy = METHODS[mode]
                sync(device)
                tick = time.perf_counter()
                result = forward(model, images, 2, device)
                sync(device)
                durations[mode] += time.perf_counter() - tick
                heads = result["x_glance"] + result["x_focus"]
                if not all(bool(torch.isfinite(head).all()) for head in heads):
                    raise RuntimeError(f"Nonfinite outputs: {mode}")
                top5 = torch.stack([head.topk(5, dim=1).indices for head in heads], dim=1).cpu().numpy()
                current[mode][start:start + len(images)] = top5
                if repetition == 0:
                    actions = [a.float().cpu().tolist() for a in result["actions"]]
                    traces = [{key: value.cpu().tolist() for key, value in trace.items()} for trace in result["crop_trace"]]
                    for local, row in enumerate(rows[start:start + len(images)]):
                        recorded[mode].append({
                            "filename": row["filename"], "class_index": row["class_index"], "group": row["group"],
                            "top5": {stage: top5[local, j].tolist() for j, stage in enumerate(stages)},
                            "actions_yx": [a[local] for a in actions],
                            "crop_trace": [{key: value[local] for key, value in trace.items()} for trace in traces],
                        })
            print("PROGRESS", repetition + 1, start + len(images), "/", len(rows), flush=True)
        if first is None:
            first = current
        for mode in modes:
            timing[mode].append(durations[mode] * 1000 / len(rows))
            changes = int((current[mode][:, :, 0] != first[mode][:, :, 0]).sum())
            consistency[mode].append(changes)
    previous_fixed = arrays_from_records(old["fixed"], stages)
    if not np.array_equal(first["fixed112"], previous_fixed):
        raise RuntimeError("Full600 fixed112 predictions differ from previous run")
    for mode in modes:
        for row, original in zip(recorded[mode], old["fixed"]):
            if row["actions_yx"][0] != original["actions_yx"][0]:
                raise RuntimeError(f"First actor position changed: {mode}")
        save(output / f"predictions-{mode}.json", recorded[mode])
    first["rgb"] = arrays_from_records(old["rgb"], stages)
    first["random"] = arrays_from_records(old["random"], stages)
    metrics = {
        "samples_per_method": len(rows), "failures": 0, "stages": stages,
        "protocol_sha256": sha256(output / "protocol.json"),
        "decode_seconds": decode_seconds,
        "equivalence": equivalence,
        "full600_fixed112_top5_equal_previous": True,
        "all_first_actor_positions_equal_previous": True,
        "methods": {}, "paired_vs_fixed112": {}, "central_first_step": {},
        "first_step_selector_diagnosis": diagnose_first_step(first, old["rgb"], rows, recorded["fixed112"]),
    }
    for mode, predictions in first.items():
        metrics["methods"][mode] = stage_metrics(predictions, rows, stages)
        if mode in modes:
            metrics["methods"][mode]["timing"] = {
                "repetitions": args.timing_repeats, "forward_ms_per_image": timing[mode],
                "median": float(np.median(timing[mode])), "min": min(timing[mode]), "max": max(timing[mode]),
                "top1_changes_from_first": consistency[mode],
            }
            metrics["methods"][mode]["windows"] = {}
            for group in ("small", "large", "overall"):
                chosen = [r for r in recorded[mode] if group == "overall" or r["group"] == group]
                metrics["methods"][mode]["windows"][group] = [
                    {
                        "sides": dict(Counter(str(int(r["crop_trace"][step]["side"])) for r in chosen)),
                        "requested_out_of_bounds": sum(not r["crop_trace"][step]["requested_fits"] for r in chosen),
                        "mean_padding_fraction": float(np.mean([r["crop_trace"][step]["padding_fraction"] for r in chosen])),
                    } for step in range(2)
                ]
        if mode != "fixed112":
            metrics["paired_vs_fixed112"][mode] = pair_stats(first["fixed112"], predictions, rows, stages, selection["seed"])
    mask = np.array([r["crop_trace"][0]["feasible"][2] for r in recorded["fixed112"]])
    central_rows = [r for r, keep in zip(rows, mask) if keep]
    metrics["central_first_step"]["definition"] = "Original first actor center can fit160 fully. Only glance and first fixation are analyzed."
    metrics["central_first_step"]["samples"] = len(central_rows)
    for mode, predictions in first.items():
        metrics["central_first_step"][mode] = stage_metrics(predictions[mask, :2], central_rows, stages[:2])
        if mode != "fixed112":
            metrics["central_first_step"].setdefault("paired_vs_fixed112", {})[mode] = pair_stats(
                first["fixed112"][mask, :2], predictions[mask, :2], central_rows, stages[:2], selection["seed"]
            )
    save(output / "metrics.json", metrics)
    print("COMPLETE", str(output), flush=True)


if __name__ == "__main__":
    main()
