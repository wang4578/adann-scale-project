import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import warnings

import numpy as np
import torch

from evaluate_learned_scale import BASE, FirstScaleDeiTS, build_batches, infer, paired_stats, save, sha256


def choose_images(data, prior_manifest, pilot):
    excluded = set(pilot.read_text(encoding="utf-8").splitlines())
    with prior_manifest.open(encoding="utf-8-sig", newline="") as source:
        excluded.update(row["filename"] for row in csv.DictReader(source))
    selected = []
    with (data / "validation-index.jsonl").open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            if row["filename"] in excluded or len(row["boxes"]) != 1 or len(row["boxes_xyxy_288_clipped"]) != 1:
                continue
            box = row["boxes"][0]
            if box["wnid"] != row["wnid"]:
                continue
            width, height = row["image_size"]
            annotation_width, annotation_height = row["annotation_size"]
            x0, y0, x1, y1 = box["raw_xml_xyxy"]
            px0, py0, px1, py1 = row["boxes_xyxy_288_clipped"][0]
            resized_width = (311 * width) // min(width, height)
            resized_height = (311 * height) // min(width, height)
            resized_box_area = (x1 - x0) * resized_width / annotation_width * (y1 - y0) * resized_height / annotation_height
            clipped_area = (px1 - px0) * (py1 - py0)
            if resized_box_area <= 0 or clipped_area < .8 * resized_box_area:
                continue
            ratio = row["largest_box_area_ratio_288"]
            if .05 < ratio <= .10:
                group = "small"
            elif .80 <= ratio < .90:
                group = "large"
            else:
                continue
            selected.append((row["filename"], row["wnid"], group, int(row["class_index"]), row["relative_path"], ratio))
    return sorted(selected)


def image_names(csv_path):
    with csv_path.open(encoding="utf-8-sig", newline="") as source:
        return {row["filename"] for row in csv.DictReader(source)}


def crop_xml_box(box, width, height):
    resized_width, resized_height = 311 * width // min(width, height), 311 * height // min(width, height)
    offset_x, offset_y = round((resized_width - 288) / 2), round((resized_height - 288) / 2)
    x0, y0, x1, y1 = box
    left = (x0 - 1) * resized_width / width - offset_x
    top = (y0 - 1) * resized_height / height - offset_y
    right = x1 * resized_width / width - offset_x
    bottom = y1 * resized_height / height - offset_y
    full_area = (right - left) * (bottom - top)
    visible = tuple(max(0, min(288, value)) for value in (left, top, right, bottom))
    a, b, c, d = visible
    retained = (c - a) * (d - b) / full_area if full_area > 0 else 0
    return visible, retained


def union_area(boxes):
    area = 0
    boundaries = sorted({box[index] for box in boxes for index in (0, 2)})
    for left, right in zip(boundaries, boundaries[1:]):
        intervals = sorted((b, d) for a, b, c, d in boxes if a <= left and c >= right)
        length, covered_until = 0, 0
        for start, stop in intervals:
            length += max(0, stop - max(start, covered_until))
            covered_until = max(covered_until, stop)
        area += (right - left) * length
    return area


def choose_multi_extremes(data, prior_manifest, pilot, extra_exclusions):
    previous = image_names(prior_manifest)
    excluded = previous | set(pilot.read_text(encoding="utf-8").splitlines())
    for exclusion in extra_exclusions:
        excluded.update(image_names(exclusion))
    single, multi = {}, []
    with (data / "validation-index.jsonl").open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            boxes = row["boxes"]
            if not boxes or any(box["wnid"] != row["wnid"] for box in boxes):
                continue
            measured = [crop_xml_box(box["raw_xml_xyxy"], *row["annotation_size"]) for box in boxes]
            if any(retained < .8 for _, retained in measured):
                continue
            ratio = union_area([box for box, _ in measured]) / 288**2
            if ratio <= .05:
                group = "small"
            elif ratio >= .90:
                group = "large"
            else:
                continue
            name = row["filename"]
            if len(boxes) == 1:
                single[name] = group
            elif name not in excluded:
                multi.append((name, row["wnid"], group, int(row["class_index"]), row["relative_path"], ratio))

    if set(single) != previous:
        raise ValueError("Original strict screening did not reproduce the prior sample IDs")
    return sorted(multi), {
        "exact_single_box_counts": dict(Counter(single.values())),
        "exact_single_box_unseen": len(set(single) - excluded),
        "multi_box_unseen_counts": dict(Counter(row[2] for row in multi)),
        "excluded_images": len(excluded),
        "definition": "Same ImageNet class for every box, all retain at least 80%, size from union of clipped boxes",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--prior-manifest", type=Path, required=True)
    parser.add_argument("--prior-pilot", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--cohort", choices=("adjacent", "multi-extreme"), default="adjacent")
    parser.add_argument("--exclude-predictions", type=Path, action="append", default=[])
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", message="Default grid_sample")
    torch.set_num_threads(4)
    torch.manual_seed(42)
    device = torch.device("cuda:0" if args.device == "cuda" else "cpu")
    args.out.mkdir(parents=True, exist_ok=True)
    if args.cohort == "multi-extreme":
        rows, selection_audit = choose_multi_extremes(args.data, args.prior_manifest, args.prior_pilot, args.exclude_predictions)
        save(args.out / "selection.json", selection_audit)
        print("SELECTION", json.dumps(selection_audit), flush=True)
    else:
        rows = choose_images(args.data, args.prior_manifest, args.prior_pilot)
    filename, classes, groups, labels, paths, ratio = map(np.asarray, zip(*rows))
    assert len(rows) == len(set(filename))
    assert set(groups) == {"small", "large"}
    print("SAMPLES", {group: int((groups == group).sum()) for group in sorted(set(groups))}, flush=True)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)["model"]
    model = FirstScaleDeiTS().eval().to(device)
    model.load_state_dict(checkpoint, strict=True)
    del checkpoint
    predictions = {BASE: [], "second96": []}
    width = args.batch_size * 20
    for offset in range(0, len(rows), width):
        batches = build_batches([args.data / path for path in paths[offset:offset + width]], args.batch_size)
        batches = [(indices + offset, images) for indices, images in batches]
        model.fine_second = None
        base = infer(model, batches, labels, device, BASE)
        model.fine_second = 96
        changed = infer(model, batches, labels, device, BASE)
        assert np.array_equal(base["top"][:, :2], changed["top"][:, :2])
        assert np.array_equal(base["first_action"], changed["first_action"])
        assert (changed["sides"][:, 0] == 112).all() and (changed["sides"][:, 1] == 96).all()
        predictions[BASE].append(base["top"][:, -1, 0])
        predictions["second96"].append(changed["top"][:, -1, 0])
        print("CHECKED", min(offset + width, len(rows)), len(rows), flush=True)
    original, second96 = (np.concatenate(predictions[name]) for name in (BASE, "second96"))
    correct_base = original == labels
    correct_96 = second96 == labels
    paired = paired_stats(correct_base, correct_96, groups, classes, np.ones(len(rows), dtype=bool))
    scores = {}
    for group in ("overall", "small", "large"):
        mask = np.ones(len(rows), dtype=bool) if group == "overall" else groups == group
        scores[group] = {"n": int(mask.sum()), "fixed112_correct": int(correct_base[mask].sum()),
                         "second96_correct": int(correct_96[mask].sum())}
    with (args.out / "predictions.csv").open("w", newline="", encoding="utf-8") as target:
        writer = csv.writer(target)
        writer.writerow(("filename", "wnid", "group", "label", "box_ratio", "fixed112", "second96"))
        writer.writerows(zip(filename, classes, groups, labels, ratio, original, second96))
    bounds = ("[0, 0.05]", "[0.90, 1]") if args.cohort == "multi-extreme" else ("(0.05, 0.10]", "[0.80, 0.90)")
    result = {"checkpoint_sha256": sha256(args.checkpoint),
              "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
              "device": str(device), "cohort": args.cohort,
              "small_ratio": bounds[0], "large_ratio": bounds[1], "fixations": 2,
              "scores": scores, "paired_vs_fixed112": paired}
    save(args.out / "metrics.json", result)
    print("COMPLETE", json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
