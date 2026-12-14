"""Rebuild the PPO, per-stage, and diagnostic comparisons on external images."""

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

from eval_metrics import ClassificationMetrics, PairedMetrics, STAGES
from intervals import bootstrap, quantile, v2_reserve_interval
from reproduce import CONDITIONS, COHORTS, METRICS, MODELS, ROOT
from reproduce import output_arguments, read_pairs, write_tables


PPO = STAGES[-1]
DIAGNOSTICS = {
    "imagenet-r-pilot": 196,
    "imagenet-v2-pilot": 64,
    "imagenet-r-smoke": 64,
    "caltech101-cpu": 645,
    "oxford-pet-cpu": 998,
}
EXPECTED_COUNTS = dict(zip(COHORTS, (30000, 10000, 2000, 1000, 12000, 645, 998), strict=True))
SCORE_HEADER = ("cohort", "model", "samples", "classes", *METRICS)
PAIR_HEADER = ("cohort", "metric", "baseline", "candidate", "samples",
               "corrected", "regressed", "delta_pp", "ci95_low_pp", "ci95_high_pp")


def score_rows(scores, labels):
    for (dataset, model), score in scores.items():
        values = score.result()
        yield (labels.get(dataset, dataset), model, values["samples"],
               values["observed_classes"], *(values[metric] for metric in METRICS))


def paired_row(cohort, metric, baseline, candidate, score, interval=None):
    result = score.result()
    bounds = interval if interval is not None else result["class_bootstrap_ci95_pp"] or ("", "")
    return (cohort, metric, baseline, candidate, result["samples"], result["corrected"],
            result["regressed"], result["delta_pp"], *bounds)


def archived_ppo_interval(cohort, metric, baseline, score):
    """Preserve the 8,000-draw intervals in the original PPO report."""
    if metric != "top1" or baseline != PPO or cohort not in {"reserve", "corrupt"}:
        return None
    counts = {2} if cohort == "reserve" else {12}
    if {n for n, _, _ in score.class_counts.values()} != counts or len(score.class_counts) != 1000:
        raise ValueError(f"Unexpected cluster sizes for archived PPO interval: {cohort}")
    changes = {label: corrected - regressed for label, (_, corrected, regressed) in score.class_counts.items()}
    if cohort == "reserve":
        return v2_reserve_interval(changes)
    # Exactly one original per class, with all twelve copies in its cluster.
    distribution = bootstrap(Counter(changes.values()), 12000, 8000, 97115)
    return [quantile(distribution, q) for q in (0.025, 0.975)]


def report(predictions):
    with (ROOT / "data/manifests/imagenet-v2-reserve.csv").open(newline="") as f:
        reserve = {r["sample_id"] for r in csv.DictReader(f)}
    scores = defaultdict(ClassificationMetrics)
    pairs = defaultdict(PairedMetrics)
    for dataset in (name for name in COHORTS if name != "reserve"):
        for sample, group, target, outcomes in read_pairs(predictions, dataset, (*STAGES, *MODELS)):
            cohorts = [dataset]
            if dataset == "imagenet-v2" and sample in reserve:
                cohorts.append("reserve")
            if dataset == "corrupt":
                cohorts.append(group)
            for cohort in cohorts:
                for model, outcome in outcomes.items():
                    scores[cohort, model].update(target, *outcome)
                for i, metric in enumerate(("top1", "top5")):
                    for baseline in (PPO, MODELS[0]):
                        pairs[cohort, metric, baseline].update(target, outcomes[baseline][i], outcomes[MODELS[1]][i])
    # Each class in ImageNet-C contains exactly one selected original, across all severities.
    for cohort, count in {**EXPECTED_COUNTS, **dict.fromkeys(CONDITIONS, 1000)}.items():
        if any(scores[cohort, model].result()["samples"] != count for model in (*STAGES, *MODELS)):
            raise ValueError(f"Incomplete predictions for {cohort}")

    diagnostics = defaultdict(ClassificationMetrics)
    diagnostic_pairs = defaultdict(PairedMetrics)
    for dataset, count in DIAGNOSTICS.items():
        for _, _, target, outcomes in read_pairs(ROOT / "data/predictions/diagnostics", dataset):
            for model, outcome in outcomes.items():
                diagnostics[dataset, model].update(target, *outcome)
            for i, metric in enumerate(("top1", "top5")):
                diagnostic_pairs[dataset, metric].update(target, outcomes[MODELS[0]][i], outcomes[MODELS[1]][i])
        if any(diagnostics[dataset, model].result()["samples"] != count for model in MODELS):
            raise ValueError(f"Incomplete diagnostic run: {dataset}")

    corruptions = []
    for group in CONDITIONS:
        kind, severity = group.split("/")
        ppo = scores[group, PPO].result()["top1_pct"]
        fusion = scores[group, MODELS[1]].result()["top1_pct"]
        corruptions.append((kind, severity, ppo, fusion, fusion - ppo,
                            scores["clean", PPO].result()["top1_pct"] - ppo,
                            scores["clean", MODELS[1]].result()["top1_pct"] - fusion))
    return {
        "external-stages.csv": (SCORE_HEADER, list(score_rows(scores, COHORTS))),
        "external-paired.csv": (PAIR_HEADER, [
            paired_row(COHORTS.get(cohort, cohort), metric, baseline, MODELS[1], score,
                       archived_ppo_interval(cohort, metric, baseline, score))
            for (cohort, metric, baseline), score in pairs.items()
        ]),
        "ppo-corruption-drop.csv": (("corruption", "severity", "ppo_top1_pct", "mobile_fusion_top1_pct",
                                     "delta_pp", "ppo_drop_pp", "mobile_fusion_drop_pp"), corruptions),
        "diagnostic-scores.csv": (SCORE_HEADER, list(score_rows(diagnostics, {}))),
        "diagnostic-paired.csv": (PAIR_HEADER, [
            paired_row(dataset, metric, *MODELS, score)
            for (dataset, metric), score in diagnostic_pairs.items()
        ]),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, default=ROOT / "data/predictions")
    args = output_arguments(parser)
    write_tables(report(args.predictions), args)
