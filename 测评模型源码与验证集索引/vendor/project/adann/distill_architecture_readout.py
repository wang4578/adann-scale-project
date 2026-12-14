import argparse
import csv
import gzip
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn.functional import cross_entropy, kl_div, log_softmax

from evaluate_adaptive_readouts import read_json, read_shards, score, split_masks, write_json
from evaluate_full_second96 import load_index
from evaluate_learned_scale import paired_class_stats, sha256
from evaluate_scale_views import combined_shards
from evaluate_tight_views import previous_scheme
from evaluate_view_fusion import current_plan, decide, group_masks, validate_cache


TOP = 32
TEMPERATURE = 2.0


def student_input(heads, single):
    base = decide(heads, single).clamp_min(1e-12).log()
    best, shortlist = base.topk(TOP, dim=1)
    temperature = heads.new_tensor(single["parameters"]["temperatures"])[None, :, None]
    probabilities = (heads / temperature).log_softmax(2)
    maximum, _ = probabilities.topk(2, dim=2)
    entropy = -(probabilities.exp() * probabilities).sum(2)
    candidate = shortlist[:, None].expand(-1, heads.shape[1], -1)
    local = probabilities.gather(2, candidate).transpose(1, 2)
    gap = local - maximum[:, None, :, 0]
    log_margin = maximum[:, :, 0] - maximum[:, :, 1]
    context = torch.cat((maximum[:, :, 0], log_margin, entropy), 1)[:, None].expand(-1, TOP, -1)
    rank = heads.new_tensor(np.log1p(np.arange(TOP)))[None, :, None].expand(len(heads), -1, -1)
    features = torch.cat((best[:, :, None], (best - best[:, :1])[:, :, None], rank,
                          local, gap, context), 2)
    return base, shortlist, features.clamp(-12, 12)


class Student(nn.Module):
    def __init__(self, width, hidden):
        super().__init__()
        self.scorer = nn.Sequential(nn.Linear(width, hidden), nn.SiLU(), nn.Linear(hidden, 1))
        nn.init.zeros_(self.scorer[-1].weight)
        nn.init.zeros_(self.scorer[-1].bias)

    def forward(self, base, shortlist, features, strength=1.0):
        relative = self.scorer(features).squeeze(-1)
        residual = strength * 0.8 * relative.tanh()
        seen = base.gather(1, shortlist)
        return base.scatter(1, shortlist, seen + residual)


def serialize(module):
    return {name: tensor.detach().cpu().tolist() for name, tensor in module.state_dict().items()}


def restore(snapshot):
    state = snapshot["state"]
    hidden, width = len(state["scorer.0.weight"]), len(state["scorer.0.weight"][0])
    model = Student(width, hidden).eval()
    model.load_state_dict({name: torch.tensor(array) for name, array in state.items()}, strict=True)
    return model


def trace_views(caches, configs, ids, labels, masks, single, teacher_scheme):
    fit, calibration = masks["fit"], masks["calibration"]
    fit_parts, cal_parts, teachers, teacher_cal = [], [], [], []
    for section, readings, _ in combined_shards(caches, ids, configs):
        fit_heads = torch.from_numpy(readings[fit[section]])
        cal_heads = torch.from_numpy(readings[calibration[section]])
        teachers.append(decide(fit_heads[:, teacher_scheme["heads"]], teacher_scheme))
        teacher_cal.append(decide(cal_heads[:, teacher_scheme["heads"]], teacher_scheme).argmax(1).numpy())
        fit_parts.append([student_input(fit_heads[:, 6 * i:6 * (i + 1)], single) for i in range(len(caches))])
        cal_parts.append(student_input(cal_heads[:, :6], single))
    versions = [tuple(torch.cat([part[i][j] for part in fit_parts]) for j in range(3)) for i in range(len(caches))]
    cal = tuple(torch.cat([part[j] for part in cal_parts]) for j in range(3))
    teacher = torch.cat(teachers)
    return versions, cal, torch.from_numpy(labels[fit]), labels[calibration], teacher, np.concatenate(teacher_cal)


def training_batch(model, arrays, truth, teacher, indices, distill_weight):
    selected = tuple(values[indices] for values in arrays)
    scored = model(*selected)
    if distill_weight == 0:
        return cross_entropy(scored, truth[indices])
    distill = kl_div(log_softmax(scored / TEMPERATURE, 1), teacher[indices], reduction="batchmean") * TEMPERATURE ** 2
    if distill_weight == 1:
        return distill
    return (1 - distill_weight) * cross_entropy(scored, truth[indices]) + distill_weight * distill


def train_trial(views, cal, labels, cal_truth, teacher, hidden, use_all, weight):
    torch.manual_seed(731)
    arrays = tuple(torch.cat([source[j] for source in views]) if use_all else views[0][j] for j in range(3))
    count = len(views) if use_all else 1
    target = labels.repeat(count)
    teacher_prob = (teacher / TEMPERATURE).softmax(1).repeat(count, 1)
    model = Student(arrays[2].shape[-1], hidden)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.02)
    plans = []
    for epoch in range(1, 11):
        model.train()
        for batch in torch.randperm(len(target)).split(128):
            optimizer.zero_grad()
            loss = training_batch(model, arrays, target, teacher_prob, batch, weight)
            loss.backward()
            optimizer.step()
        if epoch not in (2, 5, 10):
            continue
        model.eval()
        with torch.no_grad():
            for strength in (0.25, 0.5, 0.75, 1.0):
                ranks = model(*cal, strength).topk(5, dim=1).indices.numpy()
                status = score(ranks, cal_truth)
                print("STUDENT_TRIAL", hidden, use_all, weight, epoch, strength, status["hits1"], status["hits5"], flush=True)
                plans.append({"hidden": hidden, "training_views": count, "weight": weight, "epoch": epoch,
                              "strength": strength, "calibration": status, "state": serialize(model)})
    return plans


def fit(args, ids, labels, masks, configs, single, scheme, provenance):
    if (args.out / "student-frozen.pt").exists():
        raise FileExistsError("Distillation candidates are already frozen")
    views, calibration, train_y, cal_y, teacher, teacher_cal = trace_views(
        args.caches, configs, ids, labels, masks, single, scheme)
    reference = score(calibration[0].topk(5, dim=1).indices.numpy(), cal_y)
    diagnostics = {"calibration_baseline": reference, "calibration_teacher_top1": float(100 * (teacher_cal == cal_y).mean()),
                   "calibration_shortlist_contains_target": float(100 * (calibration[1].numpy() == cal_y[:, None]).any(1).mean())}
    families = {"hard": ((24, True, 0.0),), "distilled": ((24, False, 1.0), (24, True, 1.0),
                (24, True, 0.8), (48, True, 1.0))}
    frozen, trials = {}, {}
    for name, variants in families.items():
        candidates = [plan for knobs in variants for plan in train_trial(
                      views, calibration, train_y, cal_y, teacher, *knobs)]
        best = max(candidates, key=lambda plan: (plan["calibration"]["hits1"], -plan["strength"]))
        frozen[name] = best
        trials[name] = [{key: value for key, value in item.items() if key != "state"} for item in candidates]
        print("LOCK", name, {k: v for k, v in best.items() if k != "state"}, flush=True)
    torch.save({"provenance": provenance, "frozen": frozen}, args.out / "student-frozen.pt")
    write_json(args.out / "student-fit.json", {"provenance": provenance, "diagnostics": diagnostics,
                                              "trials": trials, "winners": {name: {k: v for k, v in plan.items()
                                              if k != "state"} for name, plan in frozen.items()}})


def load_comparisons(path, rows):
    with gzip.open(path, "rt", encoding="utf-8", newline="") as source:
        previous = list(csv.DictReader(source))
    if len(previous) != len(rows) or any(row["filename"] != saved["filename"] or
                                       row["class_index"] != int(saved["class_index"]) for row, saved in zip(rows, previous)):
        raise ValueError("The previous results use a different image order")
    return {name: np.asarray([[int(row[f"{head}_rank{k}"]) for k in range(1, 6)] for row in previous], dtype=np.int16)
            for name, head in (("original", "original_focus4"), ("baseline", "previous_fusion"),
                               ("teacher", "wide16_hybrid_0.2"))}


def dump_results(args, rows, labels, masks, ranks, budgets, provenance):
    subsets = group_masks(args, rows, masks)
    results = {}
    for name, top in ranks.items():
        results[name] = {}
        for group, mask in subsets.items():
            target, values = labels[mask], top[mask]
            entry = score(values, target)
            for ref in ("original", "baseline", "hard"):
                if ref == name or ref not in ranks or (ref == "hard" and name != "distilled"):
                    continue
                before = ranks[ref][mask]
                entry[f"top1_vs_{ref}"] = paired_class_stats(before[:, 0] == target, values[:, 0] == target, target)
                entry[f"top5_vs_{ref}"] = paired_class_stats((before == target[:, None]).any(1),
                                                            (values == target[:, None]).any(1), target)
            results[name][group] = entry
        print("RESULT", name, results[name]["all"], results[name]["unseen"], flush=True)
    path = args.out / "predictions.csv.gz"
    staged = path.with_suffix(".staged")
    with gzip.open(staged, "wt", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(["validation_id", "filename", "class_index",
                         *[f"{name}_rank{k}" for name in ranks for k in range(1, 6)]])
        for i, row in enumerate(rows):
            writer.writerow([row["validation_id"], row["filename"], labels[i],
                             *[name[i, k] for name in ranks.values() for k in range(5)]])
    staged.replace(path)
    write_json(args.out / "metrics.json", {"scores": results, "budgets": budgets,
                                          "predictions_sha256": sha256(path), "provenance": provenance})


def evaluate(args, rows, ids, labels, masks, configs, single, provenance):
    path = args.out / "student-frozen.pt"
    snapshot = torch.load(path, weights_only=True, map_location="cpu")
    if snapshot["provenance"] != provenance:
        raise ValueError("The full comparison differs from the frozen distillation experiment")
    predictions = load_comparisons(args.comparisons, rows)
    students = {name: (restore(plan), plan["strength"]) for name, plan in snapshot["frozen"].items()}
    for name in students:
        predictions[name] = np.empty((len(rows), 5), dtype=np.int16)
    baseline_differences = 0
    with torch.inference_mode():
        for section, logits, _ in read_shards(args.caches[0], ids, configs[0]["shard_size"]):
            bank = student_input(torch.from_numpy(logits), single)
            baseline_differences += int((bank[0].argmax(1).numpy() != predictions["baseline"][section, 0]).sum())
            for name, (module, strength) in students.items():
                predictions[name][section] = module(*bank, strength).topk(5, dim=1).indices.numpy()
    if baseline_differences:
        raise RuntimeError(f"Replayed baseline changed on {baseline_differences} images")
    budgets = {name: {"full_forwards": 4 if name == "teacher" else 1, "local_observations": 16 if name == "teacher" else 4}
               for name in predictions}
    dump_results(args, rows, labels, masks, predictions, budgets,
                 {**provenance, "snapshot_sha256": sha256(path)})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("fit", "evaluate"), required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--caches", type=Path, nargs=4, required=True)
    parser.add_argument("--single", type=Path, required=True)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--comparisons", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(5)
    index = args.data / "validation-index.jsonl"
    seen = args.data / "full_seen.txt"
    rows = load_index(index)
    ids = np.asarray([row["validation_id"] for row in rows], dtype=np.int32)
    labels = np.asarray([row["class_index"] for row in rows], dtype=np.int64)
    masks = split_masks(rows, seen)
    configs = [validate_cache(path, index, bool(i % 2), len(rows)) for i, path in enumerate(args.caches)]
    if [entry.get("resize_shorter", 311) for entry in configs] != [311, 311, 288, 288]:
        raise ValueError("The teacher requires the original and wide view pairs")
    single, teacher = current_plan(read_json(args.single)), previous_scheme(args.teacher)
    provenance = {"input_caches": configs, "seen_sha256": sha256(seen), "teacher_sha256": sha256(args.teacher),
                  "single_sha256": sha256(args.single), "code_sha256": sha256(Path(__file__)),
                  "comparisons_sha256": sha256(args.comparisons)}
    args.out.mkdir(parents=True, exist_ok=True)
    if args.phase == "fit":
        fit(args, ids, labels, masks, configs, single, teacher, provenance)
    else:
        evaluate(args, rows, ids, labels, masks, configs, single, provenance)


if __name__ == "__main__":
    main()
