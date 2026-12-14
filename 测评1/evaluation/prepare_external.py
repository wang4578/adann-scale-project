"""Prepare two frozen, label-compatible subsets without re-encoding images."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import tarfile
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from eval_data import SYNSET_TO_INDEX
from external_classes import EXTERNAL_CLASSES


SOURCES = {
    "caltech101-overlap": (
        "https://data.caltech.edu/records/mzrjq-6wc02",
        "https://huggingface.co/datasets/HuggingFaceM4/Caltech-101/resolve/main/caltech-101.zip",
        "331234750fc7f77520e50d9565e8b6907b03565e30320da1401130db08c61f91",
    ),
    "oxford-pet-overlap": (
        "https://www.robots.ox.ac.uk/~vgg/data/pets/",
        "https://huggingface.co/datasets/timm/oxford-iiit-pet/resolve/main/data/test-00000-of-00001.parquet",
        "0997d4744ee6740e96f17f56b40b97c70076a4e4dad565bc63d0ffd03906f754",
    ),
}


def caltech_images(path, categories):
    with ZipFile(path) as archive, archive.open("caltech-101/101_ObjectCategories.tar.gz") as data:
        with tarfile.open(fileobj=data, mode="r|gz") as images:
            for item in images:
                parts = Path(item.name).parts
                if (item.isfile() and len(parts) == 3 and parts[0] == "101_ObjectCategories"
                        and parts[1] in categories and re.fullmatch(r"image_\d+\.jpg", parts[2])):
                    yield parts[1], parts[2], images.extractfile(item).read()


def pet_images(path, categories):
    import pyarrow.parquet as pq

    data = pq.ParquetFile(path)
    if data.metadata.num_rows != 3669:
        raise ValueError("Expected the 3,669-image Oxford test split")
    features = json.loads(data.schema_arrow.metadata[b"huggingface"])["info"]["features"]
    names = features["label"]["names"]
    for batch in data.iter_batches(batch_size=32, columns=["image", "image_id", "label"]):
        for row in batch.to_pylist():
            category = names[row["label"]].lower()
            if category not in categories:
                continue
            image_id = row["image_id"]
            if not re.fullmatch(re.escape(category) + r"_\d+", image_id.lower()):
                raise ValueError(f"Conflicting filename and breed label for {image_id}")
            yield category, image_id + ".jpg", row["image"]["bytes"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=EXTERNAL_CLASSES)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    official, download, expected = SOURCES[args.dataset]
    with args.archive.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != expected:
            parser.error("Archive SHA-256 does not match the referenced dataset")
    mapping = EXTERNAL_CLASSES[args.dataset]
    read_images = caltech_images if args.dataset == "caltech101-overlap" else pet_images
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as temp:
        root = Path(temp) / "cohort"
        records = {}
        counts = Counter()
        for category, name, image in read_images(args.archive, mapping):
            relative = f"{category}/{name}"
            if relative in records:
                raise ValueError(f"Duplicate image ID: {relative}")
            path = root / relative
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_bytes(image)
            wnid = mapping[category]
            records[relative] = dict(relative_path=relative, wnid=wnid, class_index=SYNSET_TO_INDEX[wnid],
                                     sha256=hashlib.sha256(image).hexdigest())
            counts[category] += 1
        if set(counts) != set(mapping):
            raise ValueError(f"Missing categories: {sorted(set(mapping) - set(counts))}")
        index = root / "index.jsonl"
        index.write_text("".join(json.dumps(records[k]) + "\n" for k in sorted(records)))
        manifest = dict(dataset=args.dataset, official=official, download=download, archive_sha256=expected,
                        selection="all images of the declared categories in the source",
                        class_to_wnid=mapping, counts=dict(sorted(counts.items())), samples=len(records),
                        scoring_classes=1000, index_sha256=hashlib.sha256(index.read_bytes()).hexdigest())
        (root / "source.json").write_text(json.dumps(manifest, indent=2) + "\n")
        root.rename(args.output)
        print(args.dataset, len(records), dict(sorted(counts.items())))


if __name__ == "__main__":
    main()
