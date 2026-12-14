import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np


def read_predictions(path):
    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def ranked(rows, name):
    return np.asarray([[int(row[f"{name}_rank{k}"]) for k in range(1, 6)] for row in rows], dtype=np.int16)


def verify_pair(metric, mask, left, right, labels):
    before, after = left[mask], right[mask]
    assert metric["n"] == int(mask.sum())
    assert metric["corrected"] == int((~before & after).sum())
    assert metric["regressed"] == int((before & ~after).sum())
    delta = after.astype(np.int8) - before.astype(np.int8)
    _, codes = np.unique(labels[mask], return_inverse=True)
    sums = np.bincount(codes, weights=delta)
    counts = np.bincount(codes)
    draws = np.random.default_rng(42).integers(len(counts), size=(4000, len(counts)))
    ci = np.quantile(100 * sums[draws].sum(1) / counts[draws].sum(1), [0.025, 0.975])
    np.testing.assert_allclose([100 * delta.mean(), *ci], [metric["delta_pp"], *metric["ci95_pp"]], atol=1e-9, rtol=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--seen", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--earlier-frontier", type=Path)
    args = parser.parse_args()
    source = args.result / "predictions.csv.gz"
    frozen_path = args.result / "frozen.json"
    metrics = json.loads((args.result / "metrics.json").read_bytes())
    frozen = json.loads(frozen_path.read_bytes())
    live = json.loads((args.result / "live-check.json").read_bytes())
    assert sha256(source) == metrics["predictions_sha256"]
    assert sha256(frozen_path) == metrics["frozen_sha256"] == live["frozen_sha256"]
    assert frozen["provenance"] == metrics["provenance"]
    assert sha256(args.seen) == frozen["provenance"]["seen_sha256"]
    for family, name in frozen["winners"].items():
        assert name == max(frozen["grid"][family], key=lambda item: item["calibration"]["hits1"])["name"]
    assert set(live["checks"]) == set(frozen["winners"].values())
    assert all(item["images"] == 192 and item["top1_disagreements"] == 0 for item in live["checks"].values())
    data = read_predictions(source)
    previous = read_predictions(args.previous)
    assert len(data) == len(previous) == len({row["filename"] for row in data}) == 50000
    assert [int(row["validation_id"]) for row in data] == list(range(1, 50001))
    for identity in ("filename", "validation_id", "class_index", "split"):
        assert [row[identity] for row in data] == [row[identity] for row in previous]
    before_names = set(args.seen.read_text(encoding="utf-8-sig").splitlines())
    assert {row["filename"] for row in data if row["split"] != "unseen"} == before_names
    labels = np.asarray([int(row["class_index"]) for row in data])
    assert np.array_equal(np.bincount(labels), np.full(1000, 50))
    split = np.asarray([row["split"] for row in data])
    fit, cal = split == "fit", split == "calibration"
    assert not set(labels[fit]) & set(labels[cal])
    with args.manifest.open(encoding="utf-8-sig", newline="") as stream:
        mapping = {row["filename"]: row["group"] for row in csv.DictReader(stream)}
    size = np.asarray([mapping.get(row["filename"]) for row in data])
    masks = {"all": np.ones(len(data), dtype=bool), "fit": fit, "calibration": cal, "unseen": split == "unseen",
             "previously_used": fit | cal, "project_small": size == "small", "project_large": size == "large"}
    predictions = {name: ranked(data, name) for name in metrics["scores"]}
    comparisons = {"original_focus4": "baseline4", "previous_fusion": "4_with_global_confidence_gate"}
    for present, prior in comparisons.items():
        np.testing.assert_array_equal(predictions[present], ranked(previous, prior))
    if args.earlier_frontier:
        comparison = read_predictions(args.earlier_frontier)
        again = {name for name in predictions if name.startswith("dual8_")}
        assert len(again) == 1
        for name in again:
            np.testing.assert_array_equal(predictions[name], ranked(comparison, name))
    hits = {}
    for name, top in predictions.items():
        assert top.min() >= 0 and top.max() < 1000
        assert np.all(np.diff(np.sort(top, axis=1), axis=1) > 0)
        hits[name] = {"top1": top[:, 0] == labels, "top5": (top == labels[:, None]).any(axis=1)}
    for name, groups in metrics["scores"].items():
        for subset, recorded in groups.items():
            mask = masks[subset]
            assert recorded["n"] == int(mask.sum())
            for tag, counter in (("top1", "hits1"), ("top5", "hits5")):
                correct = hits[name][tag]
                assert recorded[counter] == int(correct[mask].sum())
                assert np.isclose(recorded[tag], 100 * correct[mask].mean())
                prefix = f"{tag}_vs_"
                for key, pair in recorded.items():
                    if key.startswith(prefix):
                        ref = key.removeprefix(prefix)
                        verify_pair(pair, mask, hits[ref][tag], correct, labels)
    evidence = {"images": len(data), "verified_previous_ranks_exact": comparisons,
                "group_counts": {name: int(mask.sum()) for name, mask in masks.items()},
                "verified_confidence_intervals": True, "winners": frozen["winners"], "live_check": live,
                "frozen_sha256": sha256(frozen_path), "predictions_sha256": sha256(source)}
    (args.result / "verified.json").write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(evidence, indent=2))


if __name__ == "__main__":
    main()
