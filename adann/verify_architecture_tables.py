import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from verify_view_results import ranked, verify_pair


def read(path):
    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def combine(directory, expected, chunks):
    target = directory / "predictions.csv.gz"
    if chunks:
        raw = b"".join((directory / f"predictions-{part:02d}").read_bytes() for part in range(chunks))
        assert hashlib.sha256(raw).hexdigest() == expected
        target.write_bytes(raw)
    assert hashlib.sha256(target.read_bytes()).hexdigest() == expected
    return read(target)


def verify(directory, chunks, prior, split_rows, manifest, same_device=False):
    metrics = json.loads((directory / "metrics.json").read_bytes())
    data = combine(directory, metrics["predictions_sha256"], chunks)
    assert len(data) == len(prior) == len(split_rows) == len({row["filename"] for row in data}) == 50000
    assert [int(row["validation_id"]) for row in data] == list(range(1, 50001))
    for column in ("filename", "validation_id", "class_index"):
        values = [row[column] for row in data]
        assert values == [row[column] for row in prior] == [row[column] for row in split_rows]
    classes = np.asarray([int(row["class_index"]) for row in data])
    assert np.array_equal(np.bincount(classes), np.full(1000, 50))
    split = np.asarray([row["split"] for row in split_rows])
    group = np.asarray([manifest.get(row["filename"]) for row in data])
    masks = {"all": np.ones(len(data), dtype=bool), "fit": split == "fit", "calibration": split == "calibration",
             "unseen": split == "unseen", "previously_used": split != "unseen",
             "project_small": group == "small", "project_large": group == "large"}
    assert int(masks["unseen"].sum()) == 42209
    scores = {name: ranked(data, name) for name in metrics["scores"]}
    references = (("original", "original"), ("baseline", "baseline"), ("recurrent_joint", "recurrent_joint")) if same_device else (
        ("original", "original_focus4"), ("baseline", "previous_fusion"), ("teacher", "wide16_hybrid_0.2"))
    for target, old in references:
        np.testing.assert_array_equal(scores[target], ranked(prior, old))
    hits = {}
    for name, top in scores.items():
        assert top.min() >= 0 and top.max() < 1000
        assert np.all(np.diff(np.sort(top, axis=1), axis=1) > 0)
        budget = metrics["budgets"][name]
        assert budget["full_forwards"] == (4 if name == "teacher" else 1)
        expected_observations = {"teacher": 16, "mobile_alone": 0}.get(name, 4)
        assert budget["local_observations"] == expected_observations
        if name == "mobile_global_adann":
            assert budget["original_global_calls"] == 0 and budget["new_global_calls"] == 1
            assert 0 < budget["global_macs_estimate"] <= budget["original_global_macs_estimate"]
        matches = top == classes[:, None]
        hits[name] = {"top1": matches[:, 0], "top5": matches.any(1)}
    for name, subsets in metrics["scores"].items():
        for subset, group in subsets.items():
            mask = masks[subset]
            assert group["n"] == int(mask.sum())
            for metric in ("top1", "top5"):
                current = hits[name][metric]
                assert group[f"hits{metric[-1]}"] == int(current[mask].sum())
                assert np.isclose(group[metric], 100 * current[mask].mean())
                for key, record in group.items():
                    if key.startswith(f"{metric}_vs_"):
                        ref = key.removeprefix(f"{metric}_vs_")
                        verify_pair(record, mask, hits[ref][metric], current, classes)
    proof = {"verified_n": len(data), "unseen": int(masks["unseen"].sum()), "all_reference_ranks_match": True,
             "paired_intervals_recomputed": True, "predictions_sha256": metrics["predictions_sha256"]}
    (directory / "verified.json").write_text(json.dumps(proof, indent=2) + "\n", encoding="utf-8")
    print(directory.name, proof, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--comparison", type=Path, required=True)
    parser.add_argument("--splits", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--result", action="append", required=True)
    parser.add_argument("--same-device-comparison", action="store_true")
    args = parser.parse_args()
    prior, splits = read(args.comparison), read(args.splits)
    with args.manifest.open(encoding="utf-8-sig", newline="") as handle:
        manifest = {row["filename"]: row["group"] for row in csv.DictReader(handle)}
    for spec in args.result:
        name, size = spec.rsplit(":", 1)
        verify(args.base / name, int(size), prior, splits, manifest, args.same_device_comparison)


if __name__ == "__main__":
    main()
