import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np

from evaluate_learned_scale import paired_class_stats, save
from verify_second_scale import crop_xml_box


def intersection(box, x, y, side):
    radius = side / 2
    left, top, right, bottom = box
    width = max(0.0, min(right, x + radius) - max(left, x - radius))
    height = max(0.0, min(bottom, y + radius) - max(top, y - radius))
    return width * height


def geometry_group(covered112, covered96):
    if covered96 >= .95:
        return "target_retained"
    if covered112 == 0:
        return "both_miss_box"
    if covered112 - covered96 >= .05:
        return "target_coverage_lost"
    return "other_partial_coverage"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--full-results", type=Path, required=True)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--main-split", type=Path, required=True)
    args = parser.parse_args()
    with args.main_split.open(encoding="utf-8", newline="") as source:
        development = {row["filename"]: row["size"] for row in csv.DictReader(source) if row["split"] == "test"}
    with args.index.open(encoding="utf-8") as source:
        boxes = {}
        for line in source:
            row = json.loads(line)
            if len(row["boxes"]) != 1 or row["boxes"][0]["wnid"] != row["wnid"]:
                continue
            box, retained = crop_xml_box(row["boxes"][0]["raw_xml_xyxy"], *row["annotation_size"])
            if retained >= .8:
                boxes[row["filename"]] = box

    records = defaultdict(list)
    with (args.full_results / "predictions.csv").open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            name = row["filename"]
            scope = "unseen_single_box" if row["previously_used"] == "0" else None
            if name in development:
                scope = "scale_scan_" + development[name]
            if scope is None or name not in boxes:
                continue
            x, y = float(row["second_x"]), float(row["second_y"])
            box = boxes[name]
            area = (box[2] - box[0]) * (box[3] - box[1])
            if not area:
                continue
            visible112, visible96 = (intersection(box, x, y, scale) for scale in (112, 96))
            a, b = visible112 / area, visible96 / area
            group = geometry_group(a, b)
            records[(scope, group)].append((row["label"] == row["fixed_focus2_prediction"],
                row["label"] == row["second96_focus2_prediction"], row["wnid"], a, b,
                visible96 / 96**2 - visible112 / 112**2))

    result = defaultdict(dict)
    for (scope, group), values in sorted(records.items()):
        baseline, second96, wnids, a, b, purity = zip(*values)
        pair = paired_class_stats(np.array(baseline), np.array(second96), np.array(wnids))
        result[scope][group] = {**pair, "fixed_top1": float(100 * np.mean(baseline)),
                                "second96_top1": float(100 * np.mean(second96)),
                                "target_coverage_change_pp": float(100 * (np.mean(b) - np.mean(a))),
                                "crop_target_share_change_pp": float(100 * np.mean(purity))}
    save(args.full_results / "geometry.json", {
        "observation": 2, "target_retained_min_fraction": .95, "coverage_loss_min_fraction": .05,
        "uses_annotations_for_analysis_only": True, "strata": result,
    })
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
