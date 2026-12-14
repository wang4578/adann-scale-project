"""Read classification benchmarks while preserving the model's label indices."""

from __future__ import annotations

import csv
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

from external_classes import EXTERNAL_CLASSES


DATASETS = ("imagenet-1k", "imagenet-r", "imagenet-v2", "imagenet-c", "scale", *EXTERNAL_CLASSES)
IMAGENET_C_CORRUPTIONS = (
    "gaussian_noise", "shot_noise", "impulse_noise", "defocus_blur", "glass_blur",
    "motion_blur", "zoom_blur", "snow", "frost", "fog", "brightness", "contrast",
    "elastic_transform", "pixelate", "jpeg_compression",
)
_IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".ppm", ".webp", ".tif", ".tiff"})
_SYNSET_PATTERN = re.compile(r"n[0-9]{8}")


def _read_synsets(filename: str, count: int) -> tuple[str, ...]:
    values = tuple(Path(__file__).with_name(filename).read_text(encoding="utf-8").split())
    if len(set(values)) != count or len(values) != count or not all(map(_SYNSET_PATTERN.fullmatch, values)):
        raise ValueError(f"Expected {count} distinct WordNet IDs in {filename}")
    return values


SYNSETS = _read_synsets("synsets.txt", 1000)
SYNSET_TO_INDEX = {synset: index for index, synset in enumerate(SYNSETS)}
_IMAGENET_R_SYNSETS = frozenset(_read_synsets("imagenet_r_wnids.txt", 200))
IMAGENET_R_CLASS_INDICES = tuple(SYNSET_TO_INDEX[synset] for synset in SYNSETS if synset in _IMAGENET_R_SYNSETS)
if len(IMAGENET_R_CLASS_INDICES) != 200:
    raise ValueError("ImageNet-R WordNet IDs do not match the ImageNet-1K label space")


@dataclass(frozen=True)
class Example:
    path: Path
    sample_id: str
    target: int
    group: str


def _is_image(path: Path) -> bool:
    return path.suffix.lower() in _IMAGE_EXTENSIONS and path.is_file()


def _folder_examples(root: Path, folder: Path, group: str = "all", *, numeric: bool = False) -> list[Example]:
    examples = []
    for label_dir in sorted(folder.iterdir()):
        label = label_dir.name
        if not label_dir.is_dir() or label.startswith("."):
            continue
        paths = [path for path in sorted(label_dir.rglob("*"))
                 if _is_image(path) and not any(part.startswith(".") for part in path.relative_to(label_dir).parts)]
        if not paths:
            continue
        if numeric and re.fullmatch(r"[0-9]+", label) and int(label) < len(SYNSETS):
            target = int(label)
        elif label in SYNSET_TO_INDEX:
            target = SYNSET_TO_INDEX[label]
        else:
            raise ValueError(f"Unknown ImageNet class directory: {label_dir}")
        examples.extend(Example(path, path.relative_to(root).as_posix(), target, group) for path in paths)
    return examples


def _relative_path(value: object) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Invalid image path: {value!r}")
    path = Path(value)
    if path.is_absolute() or ".." in path.parts or path.suffix.lower() not in _IMAGE_EXTENSIONS:
        raise ValueError(f"Expected a relative image path, got {value!r}")
    return path


def _resolve_image(root: Path, paths: tuple[Path, ...]) -> Path:
    for path in paths:
        result = root / path
        if result.is_file():
            return result
    raise FileNotFoundError(f"Image not found below {root}: {', '.join(map(str, paths))}")


def _read_index(index: Path) -> list[dict]:
    text = index.read_text(encoding="utf-8-sig")
    if index.suffix.lower() == ".jsonl":
        rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    elif index.suffix.lower() == ".json":
        rows = json.loads(text)
    else:
        raise ValueError(f"Expected a JSON or JSONL index, got {index}")
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise ValueError(f"Expected a list of image records in {index}")
    return rows


def _indexed_examples(root: Path, index: Path) -> list[Example]:
    examples = []
    for row in _read_index(index):
        relative = _relative_path(row.get("relative_path"))
        target = row.get("class_index")
        if type(target) is not int or not 0 <= target < len(SYNSETS):
            raise ValueError(f"Invalid class_index for {relative}: {target!r}")
        if "wnid" in row and row["wnid"] != SYNSETS[target]:
            raise ValueError(f"WNID and class_index disagree for {relative}")
        image = _resolve_image(root, (relative,))
        if "sha256" in row:
            with image.open("rb") as stream:
                actual = hashlib.file_digest(stream, "sha256").hexdigest()
            if actual != row["sha256"]:
                raise ValueError(f"Image SHA-256 disagrees with the index for {relative}")
        examples.append(Example(image, relative.as_posix(), target, "all"))
    return examples


def _read_csv(path: Path, required: set[str]) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError(f"Expected columns {', '.join(sorted(required))} in {path}")
        return list(reader)


def _scale_examples(root: Path, index: Path, split: Path | None) -> list[Example]:
    manifest_rows = _read_csv(index, {"image_path", "wnid", "group"})
    test_rows = None
    if split is not None:
        rows = _read_csv(split, {"filename", "class", "size", "split"})
        test_rows = {row["filename"]: row for row in rows if row["split"] == "test"}
        if len(test_rows) != sum(row["split"] == "test" for row in rows):
            raise ValueError(f"Duplicate test filenames in {split}")
    examples = []
    for row in manifest_rows:
        relative = _relative_path(row.get("image_path"))
        filename = row.get("filename") or relative.name
        if filename != relative.name:
            raise ValueError(f"Filename and image_path disagree for {relative}")
        if test_rows is not None and filename not in test_rows:
            continue
        synset, group = row["wnid"], row["group"]
        if synset not in SYNSET_TO_INDEX or group not in {"small", "large"}:
            raise ValueError(f"Invalid WNID or scale group for {relative}: {synset!r}, {group!r}")
        if test_rows is not None:
            row_split = test_rows[filename]
            if (synset, group) != (row_split["class"], row_split["size"]):
                raise ValueError(f"Manifest and split disagree for {filename}")
        path = _resolve_image(root, (relative, Path(group, synset, filename), Path("images", filename),
                                     Path(synset, filename), Path(filename)))
        examples.append(Example(path, filename, SYNSET_TO_INDEX[synset], group))
    if test_rows is not None and set(test_rows) != {row.sample_id for row in examples}:
        raise ValueError(f"Missing test filenames from manifest {index}")
    return examples


def _corruption_examples(root: Path) -> list[Example]:
    examples = []
    for corruption in IMAGENET_C_CORRUPTIONS:
        for severity in range(1, 6):
            condition = root / corruption / str(severity)
            if condition.is_dir():
                examples.extend(_folder_examples(root, condition, f"{corruption}/{severity}"))
    return examples


def load_benchmark(
    dataset: str, root: Path, *, index: Path | None = None, split: Path | None = None,
) -> tuple[list[Example], tuple[int, ...]]:
    """Return labeled samples and the prediction indices allowed by the benchmark."""
    if dataset not in DATASETS:
        raise ValueError(f"Unknown benchmark: {dataset!r}")
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {root}")
    if split is not None and dataset != "scale":
        raise ValueError("A CSV split is supported only for the scale benchmark")

    class_indices = tuple(range(len(SYNSETS)))
    if dataset == "scale":
        examples = _scale_examples(root, index or root / "manifest.csv", split)
    elif dataset in EXTERNAL_CLASSES:
        mapping = EXTERNAL_CLASSES[dataset]
        examples = _indexed_examples(root, index or root / "index.jsonl")
        folders = {Path(example.sample_id).parent.name for example in examples}
        if folders != set(mapping) or any(
            SYNSETS[example.target] != mapping[Path(example.sample_id).parent.name]
            for example in examples
        ):
            raise ValueError(f"Image index does not match the declared class mapping for {dataset}")
    elif index is not None:
        if dataset not in {"imagenet-1k", "imagenet-v2"}:
            raise ValueError(f"An image index is not supported for {dataset}")
        examples = _indexed_examples(root, index)
    elif dataset == "imagenet-c":
        examples = _corruption_examples(root)
    else:
        folder = root / "val" if dataset == "imagenet-1k" and (root / "val").is_dir() else root
        examples = _folder_examples(root, folder, numeric=dataset == "imagenet-v2")
        if dataset == "imagenet-r":
            class_indices = IMAGENET_R_CLASS_INDICES
            outside = {SYNSETS[example.target] for example in examples}.difference(_IMAGENET_R_SYNSETS)
            if outside:
                raise ValueError(f"Found classes outside the official ImageNet-R label set: {', '.join(sorted(outside))}")

    if not examples:
        raise ValueError(f"No labeled images found for {dataset} under {root}")
    if len({example.sample_id for example in examples}) != len(examples):
        raise ValueError(f"Duplicate sample IDs in {dataset} under {root}")
    return examples, class_indices
