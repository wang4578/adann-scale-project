import argparse
import hashlib
import io
import json
import re
import tarfile
from collections import Counter, defaultdict
from pathlib import Path
from xml.etree import ElementTree

from PIL import Image
import pyarrow.parquet as pq

root = Path(__file__).resolve().parent
data_root = root / "data" / "imagenet"
archives = data_root / "archives"
labels = (data_root / "validation_synset_labels.txt").read_text(encoding="utf-8").splitlines()
wnids = sorted(set(labels))
class_to_idx = {wnid: i for i, wnid in enumerate(wnids)}


def annotations():
    records = {}
    object_count = 0
    with tarfile.open(archives / "ILSVRC2012_bbox_val_v3.tgz") as tar:
        for member in tar:
            if not member.isfile() or not member.name.endswith(".xml"):
                continue
            xml = ElementTree.fromstring(tar.extractfile(member).read())
            stem = xml.findtext("filename")
            if not re.fullmatch(r"ILSVRC2012_val_\d{8}", stem or ""):
                raise RuntimeError(f"Unexpected annotation filename: {stem}")
            val_id = int(stem.rsplit("_", 1)[1])
            expected_wnid = labels[val_id - 1]
            width = int(xml.findtext("size/width"))
            height = int(xml.findtext("size/height"))
            boxes = []
            for obj in xml.findall("object"):
                box = [int(obj.findtext("bndbox/" + k)) for k in ("xmin", "ymin", "xmax", "ymax")]
                if obj.findtext("name") != expected_wnid:
                    raise RuntimeError(f"Annotation class mismatch: {stem}")
                if width <= 0 or height <= 0 or box[2] < box[0] or box[3] < box[1]:
                    raise RuntimeError(f"Invalid box: {stem}")
                boxes.append({
                    "wnid": expected_wnid,
                    "raw_xml_xyxy": box,
                    "truncated": int(obj.findtext("truncated", "0")),
                    "difficult": int(obj.findtext("difficult", "0")),
                })
            if not boxes or stem in records:
                raise RuntimeError(f"Missing or duplicate annotation: {stem}")
            ratios = [
                max(0, min(width, b["raw_xml_xyxy"][2]) - max(0, b["raw_xml_xyxy"][0]))
                * max(0, min(height, b["raw_xml_xyxy"][3]) - max(0, b["raw_xml_xyxy"][1]))
                / (width * height)
                for b in boxes
            ]
            records[stem + ".JPEG"] = {
                "filename": stem + ".JPEG",
                "validation_id": val_id,
                "wnid": expected_wnid,
                "class_index": class_to_idx[expected_wnid],
                "annotation_size": [width, height],
                "boxes": boxes,
                "largest_box_area_ratio_original": max(ratios),
            }
            object_count += len(boxes)
    if len(records) != 50000 or {r["validation_id"] for r in records.values()} != set(range(1, 50001)):
        raise RuntimeError("Annotation coverage is not exactly 50000")
    return records, object_count


def transformed_boxes(record, width, height):
    short_side = int(288 / 0.925)
    if width <= height:
        new_width, new_height = short_side, int(short_side * height / width)
    else:
        new_width, new_height = int(short_side * width / height), short_side
    left = int(round((new_width - 288) / 2))
    top = int(round((new_height - 288) / 2))
    annotation_width, annotation_height = record["annotation_size"]
    boxes = []
    ratios = []
    for obj in record["boxes"]:
        x1, y1, x2, y2 = obj["raw_xml_xyxy"]
        transformed = [
            x1 / annotation_width * new_width - left,
            y1 / annotation_height * new_height - top,
            x2 / annotation_width * new_width - left,
            y2 / annotation_height * new_height - top,
        ]
        clipped = [max(0.0, min(288.0, v)) for v in transformed]
        boxes.append(clipped)
        ratios.append(max(0.0, clipped[2] - clipped[0]) * max(0.0, clipped[3] - clipped[1]) / (288 * 288))
    return boxes, max(ratios)


def prepare_images(records):
    val_root = data_root / "val"
    val_root.mkdir(exist_ok=True)
    seen = set()
    hashes = defaultdict(list)
    counts = Counter()
    index = data_root / "validation-index.jsonl"
    temp_index = index.with_suffix(".partial")
    with temp_index.open("w", encoding="utf-8") as output:
        with tarfile.open(archives / "ILSVRC2012_img_val.tar", mode="r|") as tar:
            for member in tar:
                if not member.isfile():
                    continue
                name = Path(member.name).name
                if name not in records or name in seen:
                    raise RuntimeError(f"Unexpected or duplicate image: {member.name}")
                record = dict(records[name])
                source = tar.extractfile(member)
                raw = source.read()
                with Image.open(io.BytesIO(raw)) as image:
                    width, height = image.size
                destination = val_root / record["wnid"] / name
                destination.parent.mkdir(exist_ok=True)
                sha = hashlib.sha256(raw).hexdigest()
                if destination.exists():
                    if destination.stat().st_size != len(raw):
                        raise RuntimeError(f"Existing extracted image differs: {destination}")
                    with destination.open("rb") as f:
                        if hashlib.file_digest(f, "sha256").hexdigest() != sha:
                            raise RuntimeError(f"Existing extracted image hash differs: {destination}")
                else:
                    temporary = destination.with_suffix(".partial")
                    temporary.write_bytes(raw)
                    temporary.replace(destination)
                processed, ratio = transformed_boxes(record, width, height)
                record.update({
                    "relative_path": str(destination.relative_to(data_root)).replace("\\", "/"),
                    "sha256": sha,
                    "image_size": [width, height],
                    "boxes_xyxy_288_clipped": processed,
                    "largest_box_area_ratio_288": ratio,
                })
                output.write(json.dumps(record, ensure_ascii=True) + "\n")
                hashes[(record["class_index"], sha)].append(name)
                seen.add(name)
                counts[record["class_index"]] += 1
                if len(seen) % 5000 == 0:
                    print("EXTRACTED", len(seen), "/ 50000", flush=True)
    if len(seen) != 50000 or len(counts) != 1000 or set(counts.values()) != {50}:
        raise RuntimeError("Image coverage or class distribution failed")
    temp_index.replace(index)
    return hashes


def match_previous_data(hashes):
    destination = data_root / "previous-parquet-mapping.jsonl"
    temporary = destination.with_suffix(".partial")
    counts = Counter()
    with temporary.open("w", encoding="utf-8") as output:
        for shard_index, shard in enumerate(sorted((root / "full-validation-data").glob("*.parquet"))):
            row_index = 0
            for batch in pq.ParquetFile(shard).iter_batches(batch_size=64, columns=["image", "label"]):
                for row in batch.to_pylist():
                    sha = hashlib.sha256(row["image"]["bytes"]).hexdigest()
                    matches = hashes.get((int(row["label"]), sha), [])
                    status = "unique_exact_byte_match" if len(matches) == 1 else "ambiguous_exact_byte_match" if matches else "no_exact_byte_match"
                    counts[status] += 1
                    output.write(json.dumps({
                        "shard": shard_index, "row": row_index, "label": int(row["label"]),
                        "sha256": sha, "status": status, "canonical_filenames": matches,
                    }) + "\n")
                    row_index += 1
            print("MATCHED_PREVIOUS_SHARD", shard_index, dict(counts), flush=True)
    if sum(counts.values()) != 50000:
        raise RuntimeError("Previous data coverage mismatch")
    temporary.replace(destination)
    return dict(counts)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations-only", action="store_true")
    args = parser.parse_args()
    records, object_count = annotations()
    annotations_path = data_root / "annotation-index.jsonl"
    with annotations_path.open("w", encoding="utf-8") as output:
        for record in sorted(records.values(), key=lambda x: x["validation_id"]):
            output.write(json.dumps(record) + "\n")
    print("ANNOTATIONS_VERIFIED", len(records), "objects", object_count, flush=True)
    if args.annotations_only:
        return
    expected_md5 = {
        "ILSVRC2012_img_val.tar": "29b22e2961454d5413ddabcf34fc5622",
        "ILSVRC2012_bbox_val_v3.tgz": "f4cd18b5ea29fe6bbea62ec9c20d80f0",
    }
    for name, expected in expected_md5.items():
        with (archives / name).open("rb") as f:
            if hashlib.file_digest(f, "md5").hexdigest() != expected:
                raise RuntimeError(f"Archive MD5 mismatch: {name}")
    hashes = prepare_images(records)
    mapping = match_previous_data(hashes)
    rows = [json.loads(line) for line in (data_root / "validation-index.jsonl").open(encoding="utf-8")]
    by_class = defaultdict(list)
    for row in rows:
        by_class[row["class_index"]].append(row)
    smoke = [sorted(by_class[c], key=lambda x: x["validation_id"])[0]["relative_path"] for c in sorted(by_class)]
    (data_root / "smoke-1000.txt").write_text("\n".join(smoke) + "\n", encoding="utf-8")
    config = {
        "repository": str(root / "adann-scale-project"),
        "data_path": str(data_root),
        "validation_imagefolder": str(data_root / "val"),
        "validation_index": str(data_root / "validation-index.jsonl"),
        "annotations": str(archives / "ILSVRC2012_bbox_val_v3.tgz"),
        "checkpoint": str(root / "AdaptiveNN_ckpt.pth"),
        "input_size": 288,
        "crop_pct": 0.925,
        "glance_input_size": 112,
        "focus_patch_size": 112,
    }
    (data_root / "local-paths.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    summary = {
        "ready": True, "images": len(rows), "classes": len(by_class),
        "images_per_class": 50, "annotation_files": len(records), "objects": object_count,
        "official_md5_verified": expected_md5,
        "previous_parquet_mapping": mapping,
        "preprocessing": {"resize_short_side": int(288 / 0.925), "center_crop": 288},
        "annotation_image_size_mismatches": sum(x["annotation_size"] != x["image_size"] for x in rows),
        "fully_cropped_out_target_images": sum(x["largest_box_area_ratio_288"] == 0 for x in rows),
        "original_area_definition": "Largest target box area divided by annotation image area, raw XML xyxy coordinate differences, clipped to image bounds.",
        "processed_area_definition": "Rescale raw XML coordinates to resized image, apply exact Resize(311) and CenterCrop(288), clip to [0,288], then largest visible target box area / 288^2.",
        "size_group_thresholds": "Not assigned. Keep continuous area fractions until the experiment protocol is fixed.",
        "local_paths": config,
    }
    (data_root / "ready-summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("COURSEWORK_DATA_READY", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
