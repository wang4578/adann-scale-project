"""Recalculate image-classification metrics from paired predictions."""

import csv
import math
from collections import defaultdict
from itertools import groupby

import numpy as np


RANK_FIELDS = tuple(f"rank_{rank}" for rank in range(1, 6))
PREDICTION_FIELDS = (
    "sample_id", "group", "model", "class_index", *RANK_FIELDS,
    "confidence", "true_probability",
)
ECE_BINS = 15
CLUSTER_RESAMPLES = 4000
BOOTSTRAP_SEED = 42
STAGES = ("official_glance", *(f"official_focus{i}" for i in range(1, 5)))


class ClassificationMetrics:
    def __init__(self):
        self.top5 = 0
        self.nll = 0.0
        self.class_counts = defaultdict(lambda: [0, 0])
        self.bins = [[0, 0, 0.0] for _ in range(ECE_BINS)]

    def update(self, target, top1, top5, confidence, true_probability):
        self.top5 += top5
        self.nll -= math.log(max(true_probability, 1e-15))
        cohort = self.class_counts[target]
        cohort[0] += 1
        cohort[1] += top1
        bin_counts = self.bins[min(int(confidence * ECE_BINS), ECE_BINS - 1)]
        bin_counts[0] += 1
        bin_counts[1] += top1
        bin_counts[2] += confidence

    def result(self):
        count = sum(n for n, _ in self.class_counts.values())
        top1 = sum(hits for _, hits in self.class_counts.values())
        classes = len(self.class_counts)
        calibration_gap = sum(abs(hits - confidence) for _, hits, confidence in self.bins)
        return {
            "samples": count,
            "observed_classes": classes,
            "correct_top1": top1,
            "correct_top5": self.top5,
            "top1_pct": 100 * top1 / count,
            "top5_pct": 100 * self.top5 / count,
            "macro_top1_pct": 100 * sum(hits / n for n, hits in self.class_counts.values()) / classes,
            "nll": self.nll / count,
            "ece_15_pct": 100 * calibration_gap / count,
        }


class PairedMetrics:
    def __init__(self):
        self.class_counts = defaultdict(lambda: [0, 0, 0])

    def update(self, target, baseline, candidate):
        cluster = self.class_counts[target]
        cluster[0] += 1
        cluster[1] += not baseline and candidate
        cluster[2] += baseline and not candidate

    def result(self):
        counts, corrected, regressed = np.asarray(
            [self.class_counts[target] for target in sorted(self.class_counts)]
        ).T
        net = corrected - regressed
        interval = None
        if len(counts) >= 2:
            rng = np.random.default_rng(BOOTSTRAP_SEED)
            sampled = rng.integers(len(counts), size=(CLUSTER_RESAMPLES, len(counts)))
            changes = 100 * net[sampled].sum(axis=1) / counts[sampled].sum(axis=1)
            interval = np.percentile(changes, [2.5, 97.5]).tolist()
        return {
            "samples": int(counts.sum()),
            "corrected": int(corrected.sum()),
            "regressed": int(regressed.sum()),
            "delta_pp": float(100 * net.sum() / counts.sum()),
            "class_bootstrap_ci95_pp": interval,
        }


def read_outcomes(rows, target):
    outcomes = {}
    for row in rows:
        ranks = [int(row[field]) for field in RANK_FIELDS]
        confidence = float(row["confidence"])
        true_probability = float(row["true_probability"])
        name = row["model"]
        if not name or name in outcomes:
            raise ValueError(f"Repeated or empty model for {row['sample_id']}: {name}")
        if len(set(ranks)) != len(ranks) or any(not 0 <= rank < 1000 for rank in ranks):
            raise ValueError(f"Invalid classification ranking for {row['sample_id']}")
        if not 0 <= true_probability <= confidence + 1e-7 or not 0 <= confidence <= 1:
            raise ValueError(f"Invalid classification probability for {row['sample_id']}")
        outcomes[name] = (ranks[0] == target, target in ranks, confidence, true_probability)
    return outcomes


def score_predictions(predictions):
    """Score a CSV whose model rows are kept together for each image."""
    metrics = defaultdict(ClassificationMetrics)
    paired = defaultdict(PairedMetrics)
    matchup = ()
    seen = set()
    models = None
    with predictions.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if not set(PREDICTION_FIELDS).issubset(reader.fieldnames or ()):
            raise ValueError("Prediction CSV does not have the required columns")
        for sample_id, sample_rows in groupby(reader, key=lambda row: row["sample_id"]):
            rows = list(sample_rows)
            group = rows[0]["group"]
            target = int(rows[0]["class_index"])
            if (not sample_id or not group or sample_id in seen or not 0 <= target < 1000
                    or any(row["group"] != group or int(row["class_index"]) != target for row in rows)):
                raise ValueError(f"Invalid or conflicting sample metadata: {sample_id}")
            seen.add(sample_id)
            outcomes = read_outcomes(rows, target)
            if models is None:
                models = tuple(outcomes)
                if "official_glance" in models and "official_focus4" in models:
                    matchup += (("official_glance", "official_focus4"),)
                if "single_view" in models and "mobile_fusion" in models:
                    matchup += (("single_view", "mobile_fusion"),)
            if set(outcomes) != set(models):
                raise ValueError(f"Model predictions are incomplete for {sample_id}")
            cohorts = ("all",) if group == "all" else ("all", group)
            for cohort in cohorts:
                for name, outcome in outcomes.items():
                    metrics[cohort, name].update(target, *outcome)
                for baseline, candidate in matchup:
                    for i, metric in enumerate(("top1", "top5")):
                        paired[cohort, baseline, candidate, metric].update(
                            target, outcomes[baseline][i], outcomes[candidate][i],
                        )
    if not seen:
        raise ValueError("No predictions to score")
    summaries = defaultdict(dict)
    for (cohort, model), accumulator in metrics.items():
        summaries[cohort][model] = accumulator.result()
    comparisons = defaultdict(dict)
    for (cohort, baseline, candidate, metric), accumulator in paired.items():
        comparison = comparisons[cohort].setdefault(
            f"{candidate}_vs_{baseline}", {"baseline": baseline, "candidate": candidate}
        )
        comparison[metric] = accumulator.result()
    return {
        "scores": dict(summaries),
        "paired": dict(comparisons),
        "ece_bins": ECE_BINS,
        "class_bootstrap_resamples": CLUSTER_RESAMPLES,
        "class_bootstrap_seed": BOOTSTRAP_SEED,
    }
