"""Rebuild the report tables from paired per-image predictions."""
import argparse
import csv
import gzip
import json
import math
from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path

from eval_data import IMAGENET_R_CLASS_INDICES, SYNSETS
from eval_metrics import ClassificationMetrics, PairedMetrics, read_outcomes
from external_classes import EXTERNAL_CLASSES
from intervals import bootstrap, quantile, v2_reserve_interval

ROOT = Path(__file__).resolve().parents[1]
MODELS = ("single_view", "mobile_fusion")
METRICS = ("top1_pct", "top5_pct", "macro_top1_pct", "nll", "ece_15_pct")
CONDITIONS = [f"{kind}/{severity}" for kind in
              ("gaussian_noise", "motion_blur", "fog", "jpeg_compression") for severity in (1, 3, 5)]
EXTERNAL_COUNTS = {"caltech101-overlap": 645, "oxford-pet-overlap": 998}
COHORTS = {
    "imagenet-r": "imagenet-r/full",
    "imagenet-v2": "imagenet-v2/matched-frequency-full",
    "reserve": "imagenet-v2/matched-frequency-reserve",
    "clean": "imagenet-c/held-out-clean",
    "corrupt": "imagenet-c/held-out-corrupted",
    **{dataset: f"{dataset}/mapped-classes" for dataset in EXTERNAL_COUNTS},
}


def read_pairs(directory, dataset, models=MODELS):
    archive = directory / f"{dataset}.csv.gz"
    raw = directory / dataset / "predictions.csv"
    stream = raw.open(newline="") if raw.is_file() else gzip.open(archive, "rt", newline="")
    seen = set()
    expected_models = set(models)
    with stream:
        for sample, group in groupby(csv.DictReader(stream), key=lambda r: r["sample_id"]):
            rows = [r for r in group if r["model"] in expected_models]
            if sample in seen or len(rows) != len(models) or {r["model"] for r in rows} != expected_models:
                raise ValueError(f"Unpaired or duplicate predictions for {sample}")
            seen.add(sample)
            metadata = {(int(r["class_index"]), r["group"]) for r in rows}
            if len(metadata) != 1:
                raise ValueError(f"Conflicting labels or conditions for {sample}")
            target, condition = metadata.pop()
            yield sample, condition, target, read_outcomes(rows, target)


def report(predictions):
    manifest = ROOT / "data/manifests"
    with (manifest / "imagenet-v2-reserve.csv").open(newline="") as f:
        reserve = {r["sample_id"] for r in csv.DictReader(f)}
    frozen = {r["class_index"]: r["filename"] for r in
              map(json.loads, (manifest / "imagenet-c-selection.jsonl").read_text().splitlines())}
    results = defaultdict(ClassificationMetrics)
    r_pairs = PairedMetrics()
    changes = defaultdict(Counter)
    counts = defaultdict(Counter)
    external_pairs = {dataset: PairedMetrics() for dataset in EXTERNAL_COUNTS}
    for dataset in ("imagenet-r", "imagenet-v2", "clean", "corrupt"):
        for sample, group, label, outcomes in read_pairs(predictions, dataset):
            cohorts = [dataset]
            path = Path(sample)
            if dataset == "corrupt":
                if group not in CONDITIONS or sample != f"{group}/{SYNSETS[label]}/{frozen[label]}":
                    raise ValueError(f"Unexpected corruption or image: {sample}")
                cohorts.append(group)
            elif group != "all":
                raise ValueError(f"Unexpected group for {sample}: {group}")
            if dataset == "clean" and (path.name != frozen[label] or path.parent.name != SYNSETS[label]):
                raise ValueError(f"Unexpected clean image: {sample}")
            if dataset == "imagenet-v2":
                if path.parent.as_posix() != str(label):
                    raise ValueError(f"Unexpected V2 class: {sample}")
                if sample in reserve:
                    cohorts.append("reserve")
            if dataset == "imagenet-r":
                if label not in IMAGENET_R_CLASS_INDICES or path.parts[0] != SYNSETS[label]:
                    raise ValueError(f"Unexpected ImageNet-R class: {sample}")
                r_pairs.update(label, outcomes[MODELS[0]][0], outcomes[MODELS[1]][0])
            for key in cohorts:
                counts[key][label] += 1
                for model in MODELS:
                    results[key, model].update(label, *outcomes[model])
                changes[key][label] += int(outcomes[MODELS[1]][0]) - int(outcomes[MODELS[0]][0])
    if set(counts["imagenet-r"]) != set(IMAGENET_R_CLASS_INDICES) or sum(counts["imagenet-r"].values()) != 30000:
        raise ValueError("Incomplete ImageNet-R run")
    for key, per_class in [("imagenet-v2", 10), ("reserve", 2), ("clean", 1), ("corrupt", 12),
                           *((group, 1) for group in CONDITIONS)]:
        if counts[key] != dict.fromkeys(range(1000), per_class):
            raise ValueError(f"Incomplete class coverage for {key}")
    for dataset, expected_count in EXTERNAL_COUNTS.items():
        index = manifest / f"{dataset}-index.jsonl"
        records = [json.loads(line) for line in index.read_text().splitlines()]
        expected = {r["relative_path"]: r["class_index"] for r in records}
        if len(records) != expected_count or len(expected) != expected_count:
            raise ValueError(f"Invalid external cohort manifest for {dataset}")
        classes = EXTERNAL_CLASSES[dataset]
        expected_classes = {SYNSETS.index(wnid) for wnid in classes.values()}
        if set(expected.values()) != expected_classes:
            raise ValueError(f"Incomplete label mapping for {dataset}")
        for sample, group, label, outcomes in read_pairs(predictions, dataset):
            if group != "all" or expected.pop(sample, None) != label:
                raise ValueError(f"Unexpected sample or label for {dataset}: {sample}")
            if classes[Path(sample).parent.name] != SYNSETS[label]:
                raise ValueError(f"Class mapping mismatch for {sample}")
            for model in MODELS:
                results[dataset, model].update(label, *outcomes[model])
            external_pairs[dataset].update(label, outcomes[MODELS[0]][0], outcomes[MODELS[1]][0])
        if expected:
            raise ValueError(f"Missing {len(expected)} predictions for {dataset}")

    scores = {key: obj.result() for key, obj in results.items()}
    summary, drops = [], []
    for key, title in COHORTS.items():
        a, b = (scores[key, model] for model in MODELS)
        for metric in METRICS:
            summary.append((title, a["samples"], a["observed_classes"], metric, a[metric], b[metric],
                            b[metric] - a[metric], "natural_log" if metric == "nll" else "percentage_points"))
    for group in CONDITIONS:
        kind, severity = group.split("/")
        a, b = (scores[group, model]["top1_pct"] for model in MODELS)
        da, db = (scores["clean", model]["top1_pct"] - scores[group, model]["top1_pct"] for model in MODELS)
        drops.append((kind, severity, sum(counts[group].values()), a, b, round(b-a, 10), round(da, 10), round(db, 10)))

    # One original per class in ImageNet-C. Keep its 12 renditions together.
    distribution = bootstrap(Counter(changes["corrupt"].values()), sum(counts["corrupt"].values()), 8000, 97115)
    intervals = {
        "imagenet-r": r_pairs.result()["class_bootstrap_ci95_pp"],
        "reserve": v2_reserve_interval(changes["reserve"]),
        "corrupt": [quantile(distribution, q) for q in (0.025, 0.975)],
    }
    ci = [(COHORTS[key], 100 * sum(changes[key].values()) / sum(counts[key].values()), *bounds)
          for key, bounds in intervals.items()]
    for dataset, paired in external_pairs.items():
        result = paired.result()
        ci.append((COHORTS[dataset], result["delta_pp"], *result["class_bootstrap_ci95_pp"]))
    return {
        "benchmark-summary.csv": (("cohort", "samples", "classes", "metric", *MODELS,
                                   "mobile_fusion_minus_single_view", "delta_unit"), summary),
        "imagenet-c-top1-drop.csv": (("corruption", "severity", "matched_images", "single_view_top1_pct",
                                      "mobile_fusion_top1_pct", "mobile_fusion_minus_single_view_pp",
                                      "single_view_drop_pp", "mobile_fusion_drop_pp"), drops),
        "top1-intervals.csv": (("cohort", "delta_pp", "ci95_low_pp", "ci95_high_pp"), ci),
    }


def same_value(actual, expected):
    try:
        return math.isclose(float(actual), float(expected), rel_tol=0, abs_tol=1e-9)
    except ValueError:
        return str(actual) == expected


def output_arguments(parser):
    parser.add_argument("--output", type=Path, help="directory for recalculated CSV files")
    parser.add_argument("--check", action="store_true", help="compare with the published tables")
    args = parser.parse_args()
    if not args.output and not args.check:
        parser.error("choose --check or --output")
    return args


def write_tables(tables, args):
    for name, (header, rows) in tables.items():
        if args.check:
            with (ROOT / "data" / name).open(newline="") as stream:
                reference = csv.reader(stream)
                if tuple(next(reference)) != header:
                    raise ValueError(f"{name}: unexpected columns")
                for n, (actual, expected) in enumerate(zip(rows, reference, strict=True), 1):
                    if not all(same_value(a, b) for a, b in zip(actual, expected, strict=True)):
                        raise ValueError(f"{name}: mismatch in record {n}: {actual} != {expected}")
        if args.output:
            args.output.mkdir(exist_ok=True, parents=True)
            with (args.output / name).open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(header)
                writer.writerows(rows)
        print(f"{name}: {len(rows)} rows" + (" verified" if args.check else " written"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, default=ROOT / "data/predictions")
    args = output_arguments(parser)
    write_tables(report(args.predictions), args)


if __name__ == "__main__":
    main()
