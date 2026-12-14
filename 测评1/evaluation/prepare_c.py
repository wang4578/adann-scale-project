"""Materialize the frozen clean and corruption cohorts as links to supplied images."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import tempfile

from eval_data import SYNSETS

MANIFESTS = Path(__file__).resolve().parents[1] / "data/manifests"
CONDITIONS = {f"{kind}/{level}" for kind in ("gaussian_noise", "motion_blur", "fog", "jpeg_compression")
              for level in (1, 3, 5)}


def link_image(source, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.symlink_to(source.resolve(strict=True))


def prepare(clean, corrupt, output):
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    selection = (MANIFESTS / "imagenet-c-selection.jsonl").read_bytes()
    if hashlib.sha256(selection).hexdigest() != "d71335aee54353f0a80edf267a06a1a8c3f7d6ac348698704485022400debbed":
        raise ValueError("Unexpected frozen selection")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        staged = Path(temp) / "subset"
        selected = {}
        for line in selection.splitlines():
            row = json.loads(line)
            wnid, name = row["wnid"], row["filename"]
            selected[row["class_index"]] = (wnid, name)
            src = clean / wnid / name
            if not src.is_file():
                src = clean / name  # official flat validation archive
            link_image(src, staged / "clean" / wnid / name)
        seen = set()
        with gzip.open(MANIFESTS / "imagenet-c-checksums.jsonl.gz", "rt") as stream:
            for line in stream:
                row = json.loads(line)
                wnid, name, label, condition = row["wnid"], row["filename"], row["class_index"], row["condition"]
                if (condition not in CONDITIONS or (label, condition) in seen
                        or selected[label] != (wnid, name) or SYNSETS[label] != wnid):
                    raise ValueError(f"Unexpected frozen entry: {name} / {condition}")
                relative = Path(condition) / wnid / name
                src = corrupt / relative
                with src.open("rb") as image:
                    if hashlib.file_digest(image, "sha256").hexdigest() != row["sha256"]:
                        raise ValueError(f"Image differs from the evaluation input: {relative}")
                link_image(src, staged / "corrupt" / relative)
                seen.add((label, condition))
        if len(seen) != len(CONDITIONS) * 1000:
            raise ValueError("Incomplete ImageNet-C cohort")
        staged.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clean", required=True, type=Path, help="validation directory (flat or WNID folders)")
    parser.add_argument("--corrupt", required=True, type=Path, help="root containing corruption/severity/WNID")
    parser.add_argument("--output", required=True, type=Path, help="new directory to hold the two linked cohorts")
    args = parser.parse_args()
    prepare(args.clean, args.corrupt, args.output)
    print("Prepared 1,000 clean images and 12,000 verified renditions.")
