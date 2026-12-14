#!/usr/bin/env python3
"""Run AdaptiveNN classification or score its saved per-image rankings."""

import argparse
import csv
import hashlib
import json
import random
import shutil
import tempfile
import time
from pathlib import Path

from eval_data import DATASETS, load_benchmark
from eval_metrics import PREDICTION_FIELDS, score_predictions


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def predict_rows(writer, examples, outputs, label_indices, torch):
    canonical_labels = label_indices.cpu()
    selected = {
        name: probabilities.index_select(1, label_indices).detach().to(device="cpu", dtype=torch.float32)
        for name, probabilities in outputs.items()
    }
    target_positions = {index: i for i, index in enumerate(canonical_labels.tolist())}
    targets = torch.tensor([target_positions[example.target] for example in examples])
    ranks, confidences, truth_probabilities = {}, {}, {}
    for name, scores in selected.items():
        totals = scores.sum(dim=1, keepdim=True)
        if not torch.isfinite(scores).all() or (scores < 0).any() or (totals <= 0).any():
            raise ValueError(f"Model produced invalid probabilities: {name}")
        scores /= totals
        values, indices = scores.topk(5, dim=1)
        ranks[name] = canonical_labels[indices].tolist()
        confidences[name] = values[:, 0].tolist()
        truth_probabilities[name] = scores.gather(1, targets.unsqueeze(1)).squeeze(1).tolist()
    for i, example in enumerate(examples):
        for name in selected:
            writer.writerow((
                example.sample_id, example.group, name, example.target,
                *ranks[name][i], confidences[name][i], truth_probabilities[name][i],
            ))


def evaluate(args):
    import torch

    from eval_models import load_models

    if args.output.exists():
        raise ValueError(f"Output directory already exists: {args.output}")
    source_fingerprint = sha256(args.data_source) if args.data_source else None
    examples, label_indices = load_benchmark(args.dataset, args.data, index=args.index, split=args.split)
    available_samples = len(examples)
    if args.limit is not None and args.limit < available_samples:
        indices = random.Random(args.seed).sample(range(available_samples), args.limit)
        examples = [examples[i] for i in sorted(indices)]
    device_name = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    if device_name == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable")
    if device_name == "mps" and not torch.backends.mps.is_available():
        raise ValueError("Apple GPU (MPS) was requested but is unavailable")
    device = torch.device(device_name)
    torch.set_num_threads(args.threads)
    runner = load_models(
        repo=args.repo, checkpoint=args.checkpoint, device=device,
        mobile_export=args.mobile_export, project_work=args.project_work,
    )
    labels = torch.tensor(label_indices, dtype=torch.long, device=device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    num_samples = len(examples)
    with tempfile.TemporaryDirectory(prefix=".evaluation-", dir=args.output.parent) as temp:
        staged = Path(temp) / "result"
        staged.mkdir()
        predictions_path = staged / "predictions.csv"
        print(f"Evaluating {args.dataset}: {num_samples}/{available_samples} images on {device}", flush=True)
        started = time.perf_counter()
        with predictions_path.open("w", encoding="utf-8", newline="") as stream, torch.inference_mode():
            writer = csv.writer(stream)
            writer.writerow(PREDICTION_FIELDS)
            for start in range(0, num_samples, args.batch_size):
                batch = examples[start:start + args.batch_size]
                prepared = [runner.preprocess(sample.path) for sample in batch]
                stacked = tuple(torch.stack(views).to(device) for views in zip(*prepared, strict=True))
                predict_rows(writer, batch, runner.predict(stacked), labels, torch)
                processed = start + len(batch)
                if processed == num_samples or processed % (args.batch_size * 10) == 0:
                    print(f"{args.dataset}: {processed}/{num_samples}", flush=True)
        elapsed = time.perf_counter() - started
        metrics = score_predictions(predictions_path)
        metrics["run"] = {
            "dataset": args.dataset,
            "run_label": args.run_label,
            "available_samples": available_samples,
            "evaluated_samples": num_samples,
            "label_space_size": len(label_indices),
            "label_indices": list(label_indices),
            "checkpoint_sha256": sha256(args.checkpoint),
            "index_sha256": sha256(args.index) if args.index else None,
            "split_sha256": sha256(args.split) if args.split else None,
            "predictions_sha256": sha256(predictions_path),
            "device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
            "torch_version": torch.__version__,
            "batch_size": args.batch_size,
            "threads": args.threads,
            "sample_limit": args.limit,
            "sample_seed": args.seed,
            "total_wall_seconds_all_models": elapsed,
            "wall_ms_per_image_all_models": elapsed * 1000 / num_samples,
        }
        if args.data_source:
            metrics["run"]["data_source_manifest_sha256"] = source_fingerprint
            shutil.copyfile(args.data_source, staged / "source_manifest.json")
        if args.mobile_export:
            mobile = args.mobile_export / "global-mobile.pt" if args.mobile_export.is_dir() else args.mobile_export
            metrics["run"]["mobile_export_sha256"] = sha256(mobile)
        (staged / "metrics.json").write_text(dump(metrics), encoding="utf-8")
        print(json.dumps(metrics["scores"]["all"], indent=2), flush=True)
        staged.rename(args.output)


def dump(metrics):
    return json.dumps(metrics, ensure_ascii=False, indent=2, allow_nan=False) + "\n"


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="run models on image files")
    run.add_argument("--dataset", choices=DATASETS, required=True)
    run.add_argument("--data", type=Path, required=True)
    run.add_argument("--index", type=Path, help="optional project JSON/JSONL index or scale CSV manifest")
    run.add_argument("--split", type=Path, help="optional original scale split CSV")
    run.add_argument("--repo", type=Path, required=True, help="project source or official AdaptiveNN source")
    run.add_argument("--checkpoint", type=Path, required=True)
    run.add_argument("--project-work", type=Path, help="group12-scale directory with frozen configs")
    run.add_argument("--mobile-export", type=Path, help="directory containing global-mobile.pt and export.json")
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--run-label", default="evaluation", help="e.g. pilot or frozen-762-test")
    run.add_argument("--data-source", type=Path, help="optional source manifest to fingerprint")
    run.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    run.add_argument("--batch-size", type=positive_int, default=8)
    run.add_argument("--threads", type=positive_int, default=4)
    run.add_argument("--limit", type=positive_int, help="deterministically sample up to this many images")
    run.add_argument("--seed", type=int, default=42)
    score = commands.add_parser("score", help="recalculate metrics from a predictions.csv")
    score.add_argument("predictions", type=Path)
    args = parser.parse_args()
    if args.command == "score":
        print(dump(score_predictions(args.predictions)), end="")
    else:
        evaluate(args)


if __name__ == "__main__":
    main()
