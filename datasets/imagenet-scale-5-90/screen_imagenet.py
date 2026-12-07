"""按 AdaNN 输入画面中的目标框占比筛选 ImageNet 验证图。"""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
from io import BytesIO
from pathlib import Path
import re
import tarfile
from tempfile import NamedTemporaryFile
import time
from urllib.request import urlopen
from xml.etree import ElementTree as ET

from PIL import Image

ROOT = Path(__file__).resolve().parent
SIDE = 288
SHORT_EDGE = int(SIDE / 0.925)
MIN_RETAINED = 0.80
SMALL_MAX, LARGE_MIN = 0.05, 0.90
MIRROR = ("https://huggingface.co/datasets/danaroth/imagenet_val/"
          "resolve/902e934f29add99c41df91c56ba8d32ab06a474e")


def measure_box(original_box, width, height):
    """把 XML 框映射到 288 × 288 输入，返回可见框、占比和保留率。"""
    if width <= height:
        resized_w, resized_h = SHORT_EDGE, int(SHORT_EDGE * height / width)
    else:
        resized_w, resized_h = int(SHORT_EDGE * width / height), SHORT_EDGE
    offset_x = round((resized_w - SIDE) / 2)
    offset_y = round((resized_h - SIDE) / 2)
    xmin, ymin, xmax, ymax = original_box
    # XML 的两端都包含像素。转成从 0 开始、右下边界不计入的坐标。
    x1 = (xmin - 1) * resized_w / width - offset_x
    y1 = (ymin - 1) * resized_h / height - offset_y
    x2 = xmax * resized_w / width - offset_x
    y2 = ymax * resized_h / height - offset_y
    full_area = (x2 - x1) * (y2 - y1)
    # 保留率分母沿用试筛口径，取中心裁剪前的完整映射框面积。
    left, top, right, bottom = (max(0, min(SIDE, p)) for p in (x1, y1, x2, y2))
    visible_area = (right - left) * (bottom - top)
    return (left, top, right, bottom), visible_area / SIDE**2, visible_area / full_area


def select(annotations):
    rows = {}
    counts = Counter()
    with tarfile.open(annotations, "r|gz") as archive:
        for member in archive:
            stem = Path(member.name).stem
            if not (member.isfile() and member.name.endswith(".xml")
                    and re.fullmatch(r"ILSVRC2012_val_\d{8}", stem)):
                continue
            counts["annotations"] += 1
            xml = ET.fromstring(archive.extractfile(member).read())
            objects = xml.findall("object")
            if len(objects) != 1:
                continue
            counts["single"] += 1
            wnid = objects[0].findtext("name")
            if not wnid or not re.fullmatch(r"n\d{8}", wnid):
                raise ValueError(f"无效的类别标识：{stem}")
            width = int(xml.findtext("size/width"))
            height = int(xml.findtext("size/height"))
            fields = ("xmin", "ymin", "xmax", "ymax")
            box = tuple(int(objects[0].findtext(f"bndbox/{key}")) for key in fields)
            visible, ratio, retained = measure_box(box, width, height)
            # 用未四舍五入的比例分组，避免边界样本误分。
            if retained < MIN_RETAINED:
                continue
            counts["eligible"] += 1
            if SMALL_MAX < ratio < LARGE_MIN:
                continue
            group = "small" if ratio <= SMALL_MAX else "large"
            filename = stem + ".JPEG"
            rows[filename] = {
                "filename": filename, "wnid": wnid, "group": group,
                "original_width": width, "original_height": height,
                **dict(zip(("xml_" + k for k in fields), box)),
                **dict(zip(("input_" + k for k in fields), visible)),
                "box_ratio": ratio, "box_retained": retained,
                "image_path": (Path("images") / group / wnid / filename).as_posix(),
            }
    if not rows:
        raise ValueError("未找到符合条件的图片，请核对标注文件")
    return dict(sorted(rows.items())), counts


def check_image(data, row):
    with Image.open(BytesIO(data)) as image:
        expected_size = row["original_width"], row["original_height"]
        if image.size != expected_size:
            raise ValueError(f"{row['filename']} 尺寸为 {image.size}，标注尺寸为 {expected_size}")
        image.load()


def save_image(data, row, output):
    check_image(data, row)
    target = output / row["image_path"]
    target.parent.mkdir(parents=True, exist_ok=True)
    # 先写临时文件再替换，下载中断时不会留下半张图。
    with NamedTemporaryFile(dir=target.parent, suffix=".part", delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(data)
    try:
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)


def copy_from_source(source, missing, rows, output):
    if source.is_dir():
        for path in source.rglob("ILSVRC2012_val_*.JPEG"):
            if path.name in missing:
                save_image(path.read_bytes(), rows[path.name], output)
                missing.remove(path.name)
    else:
        # 顺序扫描官方验证集 tar，仅落盘命中的图像。
        with tarfile.open(source, "r|*") as archive:
            for member in archive:
                name = Path(member.name).name
                if member.isfile() and name in missing:
                    save_image(archive.extractfile(member).read(), rows[name], output)
                    missing.remove(name)
                    if not missing:
                        break
    if missing:
        raise FileNotFoundError(f"本地图像源缺 {len(missing)} 张，例如 {min(missing)}")


def download_one(name, row, output):
    index = int(Path(name).stem.rsplit("_", 1)[-1])
    folder = f"ILSVRC2012_val_{(index - 1) // 10000:04d}"
    for attempt in range(3):
        try:
            with urlopen(f"{MIRROR}/{folder}/{name}", timeout=40) as response:
                save_image(response.read(), row, output)
            return
        except OSError:
            if attempt == 2:
                raise
            time.sleep(2**attempt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, default=ROOT / "annotations/ILSVRC2012_bbox_val_v3.tgz")
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--images-from", type=Path, help="本地验证集 tar 或原图目录。省略则使用固定版本镜像。")
    parser.add_argument("--workers", type=int, default=12, help="并行下载数")
    args = parser.parse_args()

    rows, counts = select(args.annotations)
    args.output.mkdir(parents=True, exist_ok=True)
    missing = {name for name, row in rows.items() if not (args.output / row["image_path"]).is_file()}
    print(f"XML {counts['annotations']:,}，单框 {counts['single']:,}，裁后保留 ≥80% {counts['eligible']:,}")
    for group in ("small", "large"):
        print(f"{group}: {sum(r['group'] == group for r in rows.values()):,} 张")
    if missing and args.images_from:
        copy_from_source(args.images_from, missing, rows, args.output)
    elif missing:
        print(f"下载 {len(missing):,} 张。再次运行会跳过已有文件。")
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            downloads = pool.map(lambda name: download_one(name, rows[name], args.output), sorted(missing))
            for count, _ in enumerate(downloads, 1):
                if count % 100 == 0 or count == len(missing):
                    print(f"已下载 {count:,}/{len(missing):,} 张", flush=True)

    totals = Counter()
    for row in rows.values():
        data = (args.output / row["image_path"]).read_bytes()
        check_image(data, row)
        row["bytes"] = len(data)
        row["sha256"] = hashlib.sha256(data).hexdigest()
        totals[row["group"]] += len(data)
    # 所有图像通过核验后才发布清单。
    manifest = args.output / "manifest.csv"
    with manifest.with_suffix(".tmp").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, next(iter(rows.values())).keys())
        writer.writeheader()
        writer.writerows(rows.values())
    manifest.with_suffix(".tmp").replace(manifest)
    print(f"图片总大小 {sum(totals.values()):,} 字节（small {totals['small']:,}，large {totals['large']:,}）")


if __name__ == "__main__":
    main()
