import argparse
from pathlib import Path

import numpy as np
import torch

from distill_architecture_readout import Student, dump_results, load_comparisons, serialize, student_input
from evaluate_adaptive_readouts import read_json, score, split_masks, write_json
from evaluate_full_second96 import load_index
from evaluate_learned_scale import sha256
from evaluate_scale_views import combined_shards
from evaluate_tight_views import previous_scheme
from evaluate_view_fusion import current_plan, decide, validate_cache
from train_architecture_gate import trace_sections
from train_architecture_memory import MemoryClassifier, readout_inputs


TEMPERATURE = 2.0
FIELDS = ("heads", "memory", "positions")
RECIPE = (
    ("scores", "uniform", False),
    ("scores", "weighted", False),
    ("memory", "uniform", False),
    ("memory", "weighted", False),
    ("scores", "uniform", True),
    ("scores", "weighted", True),
    ("memory", "uniform", True),
    ("memory", "weighted", True),
)


def pack(inputs, single, parameters, mode):
    if mode == "scores":
        return student_input(inputs["heads"], single)
    return readout_inputs(*(inputs[key] for key in FIELDS), single, *parameters, "no_position")


def batched_packs(inputs, single, parameters, mode, device):
    keys = ("heads",) if mode == "scores" else FIELDS
    output = []
    with torch.no_grad():
        for start in range(0, len(inputs["heads"]), 128):
            batch = {key: inputs[key][start:start + 128].to(device) for key in keys}
            output.append(tuple(part.cpu() for part in pack(batch, single, parameters, mode)))
    return tuple(torch.cat(parts) for parts in zip(*output))


def train_sources(args, ids, labels, masks, caches, configs, teacher):
    fit, cal = masks["fit"], masks["calibration"]
    evidence = {key: [] for key in FIELDS}
    history = {key: [] for key in FIELDS}
    for section, fields in trace_sections(args.trace, ids, FIELDS):
        for key in FIELDS:
            evidence[key].append(fields[key][fit[section]])
            history[key].append(fields[key][cal[section]])
    fit_data = {key: torch.cat(value) for key, value in evidence.items()}
    validation = {key: torch.cat(value) for key, value in history.items()}
    goals, secondary_views = [], []
    for section, logits, _ in combined_shards(caches, ids, configs):
        fit_logits = torch.from_numpy(logits[fit[section]])
        goals.append(decide(fit_logits[:, teacher["heads"]], teacher))
        secondary_views.append(fit_logits.reshape(-1, 4, 6, 1000))
    goals = torch.cat(goals)
    secondary = torch.cat(secondary_views)
    torch.testing.assert_close(fit_data["heads"], secondary[:, 0], atol=0, rtol=0)
    original = (fit_data, torch.from_numpy(labels[fit]), goals, secondary)
    return original, validation, labels[cal]


def read_extra(path, teacher_sha):
    index = read_json(path / "training-index.json")
    config = read_json(path / "training-config.json")
    n = len(index)
    complete = read_json(path / "training-complete.json")
    if complete["n"] != n or config["usage"] != "fit_only" or config["teacher_sha256"] != teacher_sha:
        raise ValueError("Supplementary images use a different teacher or partition")
    parts = {key: [] for key in ("views", "teacher", "memory", "positions")}
    for start in range(0, n, config["width"]):
        stop = min(start + config["width"], n)
        with np.load(path / f"training-{start // config['width']:03d}.npz", allow_pickle=False) as block:
            np.testing.assert_array_equal(block["ids"], np.arange(start, stop))
            for key in parts:
                parts[key].append(torch.from_numpy(block[key]))
    by_class = [[] for _ in range(1000)]
    for i, row in enumerate(index):
        by_class[row["class_index"]].append(i)
    fit_indices = sorted(i for group in by_class for i in sorted(group, key=lambda row: index[row]["sha256"])[:-2])
    arrays = {key: torch.cat(segments)[fit_indices] for key, segments in parts.items()}
    labels = torch.tensor([index[i]["class_index"] for i in fit_indices], dtype=torch.long)
    teacher_top1 = (arrays["teacher"].argmax(1) == labels).float().mean().item()
    if teacher_top1 < 0.5:
        raise ValueError("Supplemental dataset labels do not align with the teacher classes")
    view = arrays["views"]
    data = {"heads": view[:, 0], "memory": arrays["memory"], "positions": arrays["positions"]}
    return (data, labels, arrays["teacher"], view), {"teacher_fit_top1": teacher_top1, "fit": len(fit_indices),
                                                   "reserved": n - len(fit_indices),
                                                   "split": "two lowest-priority SHA-256 images per class held out"}


def combine(sources, single, parameters, mode, device):
    subsets, labels, teacher = [], [], []
    for inputs, targets, posterior, views in sources:
        if mode == "scores":
            for view in range(views.shape[1]):
                subsets.append(batched_packs({"heads": views[:, view]}, single, parameters, mode, device))
                labels.append(targets)
                teacher.append(posterior)
        else:
            subsets.append(batched_packs(inputs, single, parameters, mode, device))
            labels.append(targets)
            teacher.append(posterior)
    return tuple(torch.cat(part) for part in zip(*subsets)), torch.cat(labels), torch.cat(teacher)


def objective(outputs, teacher, labels, original, loss_mode):
    probabilities = (teacher / TEMPERATURE).softmax(1)
    kl = torch.nn.functional.kl_div((outputs / TEMPERATURE).log_softmax(1), probabilities,
                                   reduction="none").sum(1) * TEMPERATURE ** 2
    ce = torch.nn.functional.cross_entropy(outputs, labels, reduction="none")
    if loss_mode == "uniform":
        return (0.85 * kl + 0.15 * ce).mean()
    gets_right = teacher.argmax(1) == labels
    old_right = original.argmax(1) == labels
    priority = 1 + 3.0 * (gets_right & ~old_right).float() + 0.75 * (~old_right).float()
    teacher_weight = torch.where(gets_right, 0.8, 0.35)
    return ((teacher_weight * kl + (1 - teacher_weight) * ce) * priority).sum() / priority.sum()


def open_module(mode, width):
    return Student(width, 32) if mode == "scores" else MemoryClassifier(width)


def calibrate(module, inputs, truth, device, strength):
    output = []
    with torch.inference_mode():
        for start in range(0, len(truth), 128):
            batch = tuple(item[start:start + 128].to(device) for item in inputs)
            output.append(module(*batch, strength).topk(5, 1).indices.cpu().numpy())
    return score(np.concatenate(output), truth)


def train_config(mode, loss_mode, use_extra, train, labels, teacher, cal, cal_y, device):
    torch.manual_seed(2219)
    width = train[2].shape[-1]
    module = open_module(mode, width).to(device)
    optimizer = torch.optim.AdamW(module.parameters(), lr=0.0008, weight_decay=0.04)
    history = []
    for epoch in range(1, 9):
        module.train()
        for batch in torch.randperm(len(labels)).split(128):
            inputs = tuple(value[batch].to(device) for value in train)
            scores = module(*inputs, 1.0)
            loss = objective(scores, teacher[batch].to(device), labels[batch].to(device), inputs[0], loss_mode)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        if epoch not in (1, 3, 5, 8):
            continue
        module.eval()
        for strength in (0.4, 0.7, 1.0, 1.4, 1.8):
            measurement = calibrate(module, cal, cal_y, device, strength)
            history.append({"width": width, "feature_mode": mode, "loss": loss_mode, "extra": use_extra,
                            "epoch": epoch, "strength": strength, "calibration": measurement,
                            "state": serialize(module)})
            print("TARGETED", mode, loss_mode, use_extra, epoch, strength,
                  measurement["hits1"], measurement["hits5"], flush=True)
    return history


def train(args, ids, labels, masks, single, teacher, parameters, configs, device, provenance):
    path = args.out / "targeted-frozen.pt"
    if path.exists():
        raise FileExistsError("The targeted candidates have already been locked")
    original, validation, cal_y = train_sources(args, ids, labels, masks, args.caches, configs, teacher)
    extra, external_split = read_extra(args.extra, provenance["teacher_sha256"]) if args.extra else (None, None)
    print("EXTRA_TEACHER", external_split, flush=True)
    history, models = {}, {}
    for mode, uses_extra in dict.fromkeys((key, extra_training) for key, _, extra_training in RECIPE
                                          if extra is not None or not extra_training):
        sources = [original, extra] if uses_extra else [original]
        training, train_y, targets = combine(sources, single, parameters, mode, device)
        calibration = batched_packs(validation, single, parameters, mode, device)
        for method in ("uniform", "weighted"):
            name = f"{mode}_{method}_{'extra' if uses_extra else 'original'}"
            trials = train_config(mode, method, uses_extra, training, train_y, targets, calibration, cal_y, device)
            history[name] = [{k: v for k, v in plan.items() if k != "state"} for plan in trials]
            models[name] = max(trials, key=lambda plan: (plan["calibration"]["hits1"], -plan["strength"]))
    shortlist = {}
    for mode in ("scores", "memory"):
        candidates = [(name, plan) for name, plan in models.items() if plan["feature_mode"] == mode]
        name, plan = max(candidates, key=lambda entry: entry[1]["calibration"]["hits1"])
        shortlist[name] = plan
        print("TARGETED_LOCK", name, {key: val for key, val in plan.items() if key != "state"}, flush=True)
    torch.save({"provenance": provenance, "plans": shortlist}, path)
    write_json(args.out / "targeted-fit.json", {"provenance": provenance, "extra_split": external_split, "trials": history,
                                               "winners": {name: {k: v for k, v in plan.items() if k != "state"}
                                                           for name, plan in shortlist.items()}})


def evaluate(args, rows, ids, labels, masks, single, parameters, device, provenance):
    path = args.out / "targeted-frozen.pt"
    snapshot = torch.load(path, weights_only=True, map_location="cpu")
    if snapshot["provenance"] != provenance:
        raise ValueError("The full comparison differs from the locked experiment")
    predictions = load_comparisons(args.comparisons, rows)
    candidates = {}
    for name, plan in snapshot["plans"].items():
        module = open_module(plan["feature_mode"], plan["width"]).to(device).eval()
        module.load_state_dict({key: torch.tensor(value) for key, value in plan["state"].items()}, strict=True)
        candidates[name] = (module, plan)
        predictions[name] = np.empty((len(rows), 5), dtype=np.int16)
    with torch.inference_mode():
        for section, fields in trace_sections(args.trace, ids, FIELDS):
            for offset in range(0, len(fields["heads"]), 128):
                batch = {key: values[offset:offset + 128].to(device) for key, values in fields.items()}
                start = section.start + offset
                for name, (module, plan) in candidates.items():
                    signals = pack(batch, single, parameters, plan["feature_mode"])
                    chosen = module(*signals, plan["strength"]).topk(5, 1).indices.cpu().numpy()
                    predictions[name][start:start + len(chosen)] = chosen
            print(f"TARGETED_EVAL {section.stop}/{len(ids)}", flush=True)
    budgets = {name: {"local_observations": 16 if name == "teacher" else 4, "full_forwards": 4 if name == "teacher" else 1}
               for name in predictions}
    dump_results(args, rows, labels, masks, predictions, budgets, {**provenance, "snapshot_sha256": sha256(path)})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("fit", "evaluate"), required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--caches", type=Path, nargs=4, required=True)
    parser.add_argument("--extra", type=Path)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--single", type=Path, required=True)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--comparisons", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    torch.set_num_threads(4)
    index = args.data / "validation-index.jsonl"
    seen = args.data / "full_seen.txt"
    rows = load_index(index)
    labels = np.asarray([row["class_index"] for row in rows], dtype=np.int64)
    ids = np.asarray([row["validation_id"] for row in rows], dtype=np.int32)
    masks = split_masks(rows, seen)
    single, teacher = current_plan(read_json(args.single)), previous_scheme(args.teacher)
    config = read_json(args.trace / "config.json")
    configs = [validate_cache(path, index, bool(i % 2), len(rows)) for i, path in enumerate(args.caches)]
    if config["index_sha256"] != sha256(index) or config["checkpoint_sha256"] != sha256(args.checkpoint):
        raise ValueError("Tracing inputs do not match")
    provenance = {"trace": config, "source_views": configs, "seen_sha256": sha256(seen), "teacher_sha256": sha256(args.teacher),
                  "single_sha256": sha256(args.single), "comparisons_sha256": sha256(args.comparisons),
                  "code_sha256": sha256(Path(__file__)),
                  "extra_sha256": sha256(args.extra / "training-config.json") if args.extra else None}
    device = torch.device(args.device)
    checkpoint = torch.load(args.checkpoint, weights_only=True, map_location="cpu")["model"]
    parameters = tuple(checkpoint[f"focus_net.head.{key}"].float().to(device) for key in ("weight", "bias"))
    del checkpoint
    args.out.mkdir(parents=True, exist_ok=True)
    if args.phase == "fit":
        train(args, ids, labels, masks, single, teacher, parameters, configs, device, provenance)
    else:
        evaluate(args, rows, ids, labels, masks, single, parameters, device, provenance)


if __name__ == "__main__":
    main()
