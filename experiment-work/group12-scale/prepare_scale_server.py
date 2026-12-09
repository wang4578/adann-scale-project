import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import gzip
import hashlib
import json
from pathlib import Path
import tarfile
import time
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parent
IMAGENET = (
    "https://huggingface.co/datasets/satabios/imagenet_val/resolve/"
    "1f582259dd8c165c13c062ac648cd00c98e33b49/ILSVRC2012_img_val.tar"
)
CHECKPOINT = (
    "https://drive.usercontent.google.com/download?"
    "id=1OIPZyTozJatdd40VZKaJHsw0ShaujQ0Y&export=download&confirm=t"
)
IMAGENET_SIZE = 6744924160
MANIFEST_SHA256 = "9534066734e21b61a972c5066d7e7ec5522748f783959ba9dcbb1f4c3d8e49c7"
MAX_RANGE = 4 * 1024 * 1024
MAX_GAP = 64 * 1024


def verified(path, size, algorithm, digest):
    if not path.is_file() or path.stat().st_size != size:
        return False
    with path.open("rb") as source:
        return hashlib.file_digest(source, algorithm).hexdigest() == digest


def download(url, path, size, algorithm, digest):
    if verified(path, size, algorithm, digest):
        return
    partial = path.with_name(path.name + ".partial")
    for attempt in range(4):
        try:
            offset = partial.stat().st_size if partial.is_file() else 0
            if offset < size:
                request = Request(url, headers={"Range": f"bytes={offset}-"})
                with urlopen(request, timeout=40) as source:
                    resumed = source.status == 206 and source.headers.get("Content-Range", "").startswith(f"bytes {offset}-")
                    if not resumed and source.status != 200:
                        raise OSError("Unexpected download range")
                    progress = offset if resumed else 0
                    next_report = progress
                    with partial.open("ab" if resumed else "wb") as output:
                        while chunk := source.read(1024 * 1024):
                            output.write(chunk)
                            progress += len(chunk)
                            if progress > size:
                                raise OSError("Download exceeded the expected file size")
                            if progress >= next_report:
                                print(path.name, progress, size, flush=True)
                                next_report = progress + 64 * 1024 * 1024
            if not verified(partial, size, algorithm, digest):
                raise ValueError(f"Downloaded file failed {algorithm} validation: {partial}")
            partial.replace(path)
            return
        except OSError:
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


def load_manifest(manifest):
    with manifest.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != MANIFEST_SHA256:
            raise ValueError("Unexpected ImageNet manifest digest")
    with manifest.open(encoding="utf-8-sig", newline="") as source:
        rows = list(csv.DictReader(source))
    names = {row["filename"] for row in rows}
    if len(rows) != 3665 or len(names) != 3665 or any(Path(name).name != name for name in names):
        raise ValueError("Unexpected ImageNet scale manifest")
    return rows


def build_offsets(archive, rows, destination):
    if not verified(archive, IMAGENET_SIZE, "md5", "29b22e2961454d5413ddabcf34fc5622"):
        raise ValueError("Unexpected ImageNet archive digest")
    pending = {row["filename"]: row for row in rows}
    found = {}
    with tarfile.open(archive, mode="r:") as source:
        for member in source:
            name = Path(member.name).name
            if member.isfile() and name in pending:
                row = pending.pop(name)
                with source.extractfile(member) as content:
                    if member.size != int(row["bytes"]) or hashlib.file_digest(content, "sha256").hexdigest() != row["sha256"]:
                        raise ValueError(f"Archive image failed validation: {name}")
                found[name] = member.offset_data
            if not pending:
                break
    if pending:
        raise ValueError(f"Missing {len(pending)} manifest images in archive")
    destination.write_bytes(gzip.compress(json.dumps(found, separators=(",", ":")).encode(), mtime=0))


def store_image(images, name, row, payload):
    if len(payload) != int(row["bytes"]) or hashlib.sha256(payload).hexdigest() != row["sha256"]:
        raise ValueError(f"Image failed validation: {name}")
    destination = images / name
    staged = destination.with_name(name + ".partial")
    staged.write_bytes(payload)
    staged.replace(destination)


def image_ranges(rows, offsets):
    entries = sorted((offsets[name], name, row) for name, row in rows.items())
    windows = []
    for start, name, row in entries:
        end = start + int(row["bytes"])
        if start < 0 or end > IMAGENET_SIZE or end <= start:
            raise ValueError(f"Invalid archive offsets for {name}")
        if windows and start < windows[-1][1]:
            raise ValueError(f"Overlapping archive offsets for {name}")
        entry = (start, end, name, row)
        if windows and start - windows[-1][1] <= MAX_GAP and end - windows[-1][0] <= MAX_RANGE:
            windows[-1][1] = end
            windows[-1][2].append(entry)
        else:
            windows.append([start, end, [entry]])
    return windows


def read_range(start, end):
    header = f"bytes={start}-{end - 1}"
    for attempt in range(3):
        try:
            with urlopen(Request(IMAGENET, headers={"Range": header}), timeout=25) as source:
                if source.status != 206 or source.headers.get("Content-Range") != f"bytes {start}-{end - 1}/{IMAGENET_SIZE}":
                    raise OSError("Mirror did not return the requested byte range")
                payload = source.read(end - start + 1)
                if len(payload) != end - start:
                    raise OSError("Mirror returned an incomplete byte range")
                return payload
        except OSError:
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)


def fetch_ranges(rows, offsets, images):
    windows = image_ranges(rows, offsets)

    def fetch(window):
        start, end, entries = window
        payload = read_range(start, end)
        for left, right, name, row in entries:
            store_image(images, name, row, payload[left - start:right - start])
        return len(entries)

    print(f"Fetching {len(rows)} images in {len(windows)} ranges, {sum(end - start for start, end, _ in windows)} bytes", flush=True)
    completed = 0
    with ThreadPoolExecutor(max_workers=4) as pool:
        for index in range(0, len(windows), 24):
            completed += sum(pool.map(fetch, windows[index:index + 24]))
            if index % 240 == 0 or index + 24 >= len(windows):
                print(f"Validated {completed}/{len(rows)} images", flush=True)


def prepare_images():
    manifest = ROOT / "manifest.csv"
    data = ROOT / "scale-data"
    images = data / "images"
    images.mkdir(parents=True, exist_ok=True)
    rows = load_manifest(manifest)
    pending = {row["filename"]: row for row in rows if not verified(
        images / row["filename"], int(row["bytes"]), "sha256", row["sha256"]
    )}
    if pending:
        archive = ROOT / "ILSVRC2012_img_val.tar"
        offset_file = ROOT / "image-offsets.json.gz"
        if offset_file.is_file() and not archive.is_file():
            with gzip.open(offset_file, "rt", encoding="utf-8") as source:
                offsets = json.load(source)
            try:
                fetch_ranges(pending, offsets, images)
                pending.clear()
            except OSError as error:
                print(f"Range download interrupted ({type(error).__name__}); using the original tar", flush=True)
                pending = {name: row for name, row in pending.items() if not verified(
                    images / name, int(row["bytes"]), "sha256", row["sha256"]
                )}
        if pending:
            download(IMAGENET, archive, IMAGENET_SIZE, "md5", "29b22e2961454d5413ddabcf34fc5622")
            with tarfile.open(archive, mode="r:") as source:
                for member in source:
                    name = Path(member.name).name
                    if name in pending and member.isfile():
                        row = pending.pop(name)
                        with source.extractfile(member) as content:
                            store_image(images, name, row, content.read())
                    if not pending:
                        break
    if pending:
        raise ValueError(f"Missing {len(pending)} manifest images")
    (data / "manifest.csv").write_bytes(manifest.read_bytes())
    print("3665 ImageNet images validated", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--build-offsets", type=Path)
    args = parser.parse_args()
    if args.build_offsets is not None:
        build_offsets(args.build_offsets, load_manifest(ROOT / "manifest.csv"), ROOT / "image-offsets.json.gz")
        return
    prepare_images()
    download(CHECKPOINT, ROOT / "AdaptiveNN_ckpt.pth", 360950790, "sha256",
             "b7413f83fb5b99aeba76ff60c66c3049c6c4f4232c6f530e5e414ee214b2a316")
    print("Official checkpoint validated", flush=True)


if __name__ == "__main__":
    main()
