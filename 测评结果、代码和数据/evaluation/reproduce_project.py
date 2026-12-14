"""Score the project's archived ImageNet-1K, reserve, and scale experiments."""

import argparse
import csv
import gzip
from collections import Counter, defaultdict
from itertools import chain

from eval_data import SYNSETS
from eval_metrics import PairedMetrics
from reproduce import ROOT, output_arguments, write_tables
from reproduce_external import PAIR_HEADER, paired_row


EYES = ("glance", "focus_1", "focus_2", "focus_3", "focus_4")
MOBILE = "mobile_global_adann"
DATA = ROOT / "data/project"


def rows(name, id_field, count):
    seen = set()
    with gzip.open(DATA / f"{name}.csv.gz", "rt", newline="") as stream:
        for row in csv.DictReader(stream):
            identifier = row[id_field]
            if not identifier or identifier in seen:
                raise ValueError(f"{name}: empty or duplicate sample ID {identifier!r}")
            seen.add(identifier)
            yield row
    if len(seen) != count:
        raise ValueError(f"{name}: expected {count} unique rows, got {len(seen)}")


def ranked_hits(row, model, suffix, target):
    ranks = [int(row[f"{model}{suffix}{k}"]) for k in range(1, 6)]
    if len(set(ranks)) != len(ranks) or any(not 0 <= rank < len(SYNSETS) for rank in ranks):
        raise ValueError(f"Invalid ranking in {model}")
    return ranks[0] == target, target in ranks


class ProjectScores:
    def __init__(self):
        self.counts = defaultdict(Counter)
        self.pairs = defaultdict(PairedMetrics)

    def add(self, study, cohort, target, outcomes, comparisons=()):
        for model, (top1, top5) in outcomes.items():
            counts = self.counts[study, cohort, model]
            counts["samples"] += 1
            counts["top1"] += top1
            counts["top5"] += top5
        for baseline, candidate in comparisons:
            for i, metric in enumerate(("top1", "top5")):
                self.pairs[study, cohort, metric, baseline, candidate].update(
                    target, outcomes[baseline][i], outcomes[candidate][i]
                )

    def tables(self):
        scores = []
        for (study, cohort, model), counts in self.counts.items():
            n, a, b = (counts[field] for field in ("samples", "top1", "top5"))
            scores.append((study, cohort, model, n, a, b, 100 * a / n, 100 * b / n))
        return {
            "project-scores.csv": (("study", "cohort", "model", "samples", "correct_top1", "correct_top5",
                                    "top1_pct", "top5_pct"), scores),
            "project-paired.csv": (("study", *PAIR_HEADER), [
                (study, *paired_row(cohort, metric, baseline, candidate, score))
                for (study, cohort, metric, baseline, candidate), score in self.pairs.items()
            ]),
        }


def report():
    scores = ProjectScores()
    used = set((DATA / "full_seen.txt").read_text().splitlines())
    with (DATA / "scale-manifest.csv").open(encoding="utf-8-sig", newline="") as stream:
        scale = {r["filename"]: (r["group"], SYNSETS.index(r["wnid"])) for r in csv.DictReader(stream)}
    if len(used) != 7791 or Counter(group for group, _ in scale.values()) != {"small": 1106, "large": 2559}:
        raise ValueError("The archived development or scale manifest is incomplete")

    for row in rows("imagenet1k-original", "sample_id", 50000):
        target = int(row["class_index"])
        outcomes = {stage: ranked_hits(row, stage, ":", target) for stage in EYES}
        scores.add("official-stages", "all", target, outcomes, (("glance", "focus_4"),))

    whole = {}
    branches = ("original", "baseline", "recurrent_joint", "mobile_alone", "local_alone", MOBILE)
    comparisons = tuple(("baseline", branch) for branch in branches if branch != "baseline") + (("original", MOBILE),)
    for row in rows("imagenet1k-mobile", "filename", 50000):
        name, target = row["filename"], int(row["class_index"])
        outcomes = {model: ranked_hits(row, model, "_rank", target) for model in branches}
        whole[name] = (target, outcomes)
        cohorts = ["all", "previously_used" if name in used else "unseen"]
        if name in scale:
            group, manifest_target = scale[name]
            if manifest_target != target:
                raise ValueError(f"Scale manifest label mismatch for {name}")
            cohorts.append(f"project_{group}")
        for cohort in cohorts:
            scores.add("imagenet1k-mobile", cohort, target, outcomes, comparisons)
    if not used | set(scale) <= whole.keys():
        raise ValueError("ImageNet-1K predictions do not cover the archived manifests")

    for row in rows("imagenetv2-project-reserve", "sha256", 2000):
        target = int(row["class_index"])
        outcomes = {model: ranked_hits(row, model, "_rank", target) for model in ("baseline", "mobile_alone", MOBILE)}
        scores.add("imagenetv2-project-reserve", "reserve", target, outcomes, (("baseline", MOBILE),))

    for row in rows("imagenet1k-second96", "filename", 50000):
        target, name = int(row["label"]), row["filename"]
        if name not in whole or whole[name][0] != target or bool(int(row["previously_used"])) != (name in used):
            raise ValueError(f"Invalid archived split or label for {name}")
        for eye in ("glance", "focus1", "focus2", "focus3", "focus4"):
            outcomes = {
                model: (int(row[f"{model}_{eye}_prediction"]) == target, bool(int(row[f"{model}_{eye}_top5"])))
                for model in ("fixed", "second96")
            }
            pairs = (("fixed", "second96"),) if eye in ("focus2", "focus4") else ()
            scores.add(f"second96-{eye}", "all", target, outcomes, pairs)
            if name not in used:
                scores.add(f"second96-{eye}", "unseen", target, outcomes, pairs)

    for study in ("fixed600", "rgb600"):
        for row in rows(study, "sample_id", 600):
            target, name = int(row["class_index"]), row["sample_id"]
            group = row["scale"]
            if group not in {"small", "large"} or whole[name][0] != target or name not in used:
                raise ValueError(f"Invalid development image or scale label for {name}")
            stages = defaultdict(dict)
            for key in row:
                if not key.endswith(":1"):
                    continue
                model, stage, _ = key.split(":")
                stages[stage][model] = ranked_hits(row, f"{model}:{stage}", ":", target)
            for stage, outcomes in stages.items():
                pairs = tuple(("fixed112", model) for model in outcomes if model != "fixed112")
                for cohort in ("all", group):
                    scores.add(f"{study}-{stage}", cohort, target, outcomes, pairs if stage == "focus_2" else ())
            if study == "fixed600":
                outcomes = stages["focus_2"] | {model: whole[name][1][model] for model in ("original", MOBILE)}
                for cohort in ("all", group):
                    scores.add("fixed600-vs-final", cohort, target, outcomes, (("original", MOBILE),))

    for row in rows("scale762-test", "filename", 762):
        target, name = int(row["class_index"]), row["filename"]
        group = row["project_group"]
        if scale[name] != (group, target):
            raise ValueError(f"Invalid 762-image scale label for {name}")
        readouts = ("terminal", "fused")
        for readout in readouts:
            suffix = f"_{readout}_"
            models = [key.removesuffix(f"{suffix}1") for key in row if key.endswith(f"{suffix}1")]
            outcomes = {model: ranked_hits(row, model, suffix, target) for model in models}
            pairs = tuple(("fixed112", model) for model in outcomes if model != "fixed112")
            for cohort in ("all", group):
                scores.add(f"scale762-{readout}", cohort, target, outcomes, pairs)

    return scores.tables()


if __name__ == "__main__":
    args = output_arguments(argparse.ArgumentParser(description=__doc__))
    write_tables(report(), args)
