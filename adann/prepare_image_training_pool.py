import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from collect_extra_architecture_data import descriptor, extract
from evaluate_adaptive_readouts import write_json
from evaluate_full_second96 import load_index
from evaluate_learned_scale import sha256


def near(hashes, signatures):
    return any((first ^ second).bit_count() <= 4 for first in hashes for second in signatures)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--archives", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--variants", nargs="+", choices=("matched-frequency", "top-images", "threshold0.7"),
                        default=("matched-frequency", "top-images", "threshold0.7"))
    args = parser.parse_args()
    if args.variants[0] != "matched-frequency" or len(args.variants) != len(set(args.variants)):
        parser.error("Use matched-frequency first to preserve its class-balanced reserve")
    index = args.validation / "validation-index.jsonl"
    validation = load_index(index)
    args.out.mkdir(parents=True, exist_ok=True)
    exact = set()
    hashes_by_class = [[] for _ in range(1000)]
    kept, excluded, reserve = [], [], []
    provenance = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        features = pool.map(descriptor, (args.validation / row["relative_path"] for row in validation))
        for row, (digest, hashes) in zip(validation, features, strict=True):
            exact.add(digest)
            hashes_by_class[row["class_index"]].extend(hashes)
        for variant in args.variants:
            archive = args.archives / f"imagenetv2-{variant}.tar.gz"
            base = args.out / "images" / variant
            files = extract(archive, base)
            descriptors = list(pool.map(descriptor, (base / path for path in files)))
            entries = [({"relative_path": (Path("images") / variant / path).as_posix(),
                         "class_index": int(path.parent.name), "sha256": digest, "source": variant}, hashes)
                       for path, (digest, hashes) in zip(files, descriptors, strict=True)]
            held = set()
            if variant == "matched-frequency":
                per_class = [[] for _ in range(1000)]
                for i, (row, hashes) in enumerate(entries):
                    label = row["class_index"]
                    if row["sha256"] not in exact and not near(hashes, hashes_by_class[label]):
                        per_class[label].append(i)
                held = {i for group in per_class for i in sorted(group, key=lambda i: entries[i][0]["sha256"])[-2:]}
                if len(held) != 2000:
                    raise ValueError("Expected ImageNetV2 matched-frequency to provide two reserve samples per class")
                for i in sorted(held):
                    row, hashes = entries[i]
                    reserve.append(row)
                    exact.add(row["sha256"])
                    hashes_by_class[row["class_index"]].extend(hashes)
            kept_before = len(kept)
            for i, (row, hashes) in enumerate(entries):
                if i in held:
                    continue
                digest, label = row["sha256"], row["class_index"]
                identical = digest in exact
                similar = near(hashes, hashes_by_class[label])
                if identical or similar:
                    excluded.append({**row, "exact": identical, "near": similar})
                    continue
                kept.append(row)
                exact.add(digest)
                hashes_by_class[label].extend(hashes)
            count = len(kept) - kept_before
            provenance.append({"source": variant, "archive_sha256": sha256(archive), "kept": count,
                               "raw_samples": len(entries), "reserved": len(held)})
            print("V2_POOL", variant, count, len(held), flush=True)
    if len(kept) < 12000:
        raise ValueError("The pooled variants have too little distinct additional training data")
    write_json(args.out / "fit-index.json", kept)
    write_json(args.out / "reserve-index.json", reserve)
    write_json(args.out / "deduplication.json", {"kept": len(kept), "reserve": len(reserve), "excluded": excluded,
                                               "original_index_sha256": sha256(index), "archives": provenance})


if __name__ == "__main__":
    main()
