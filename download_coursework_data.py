import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import requests

import full_validation_download as transfer

sys.stdout.reconfigure(encoding="utf-8")
root = Path(__file__).resolve().parent
data_root = root / "data" / "imagenet"
archives = data_root / "archives"
archives.mkdir(parents=True, exist_ok=True)
repo = "satabios/imagenet_val"
revision = "1f582259dd8c165c13c062ac648cd00c98e33b49"
expected = {
    "ILSVRC2012_bbox_val_v3.tgz": {
        "size": 2221290,
        "sha256": "994500634aefcd26e188b5d0cb10e062e954abef4edaa263dfbdae9c0f785257",
        "md5": "f4cd18b5ea29fe6bbea62ec9c20d80f0",
    },
    "ILSVRC2012_img_val.tar": {
        "size": 6744924160,
        "sha256": "c7e06a6c0baccf06d8dbeb6577d71efff84673a5dbdd50633ab44f8ea0456ae0",
        "md5": "29b22e2961454d5413ddabcf34fc5622",
    },
}
existing_manifest = json.loads((root / "full-validation-manifest.json").read_text(encoding="utf-8"))
verified = []
for record in existing_manifest["files"]:
    path = root / "full-validation-data" / Path(record["path"]).name
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != record["sha256"]:
        raise RuntimeError(f"Existing shard failed verification: {path}")
    verified.append({"file": str(path), "sha256": digest, "bytes": path.stat().st_size})
checkpoint = root / "AdaptiveNN_ckpt.pth"
with checkpoint.open("rb") as f:
    checkpoint_sha = hashlib.file_digest(f, "sha256").hexdigest()
if checkpoint_sha != "b7413f83fb5b99aeba76ff60c66c3049c6c4f4232c6f530e5e414ee214b2a316":
    raise RuntimeError("Existing checkpoint failed verification")
(data_root / "existing-data-verification.json").write_text(json.dumps({
    "parquet_shards": verified,
    "checkpoint": str(checkpoint),
    "checkpoint_sha256": checkpoint_sha,
}, indent=2), encoding="utf-8")
print("EXISTING_DATA_VERIFIED", len(verified), flush=True)
labels_path = data_root / "validation_synset_labels.txt"
labels_url = "https://raw.githubusercontent.com/tensorflow/models/master/research/slim/datasets/imagenet_2012_validation_synset_labels.txt"
if not labels_path.exists():
    response = requests.get(labels_url, timeout=60)
    response.raise_for_status()
    temp = labels_path.with_suffix(".partial")
    temp.write_bytes(response.content)
    temp.replace(labels_path)
labels = labels_path.read_text(encoding="utf-8").splitlines()
counts = Counter(labels)
if len(labels) != 50000 or len(counts) != 1000 or set(counts.values()) != {50}:
    raise RuntimeError("Invalid validation label mapping")
manifest = {
    "repository": repo,
    "revision": revision,
    "official_reference": "https://image-net.org/challenges/LSVRC/2012/2012-downloads.php",
    "purpose": "Fixed-step baseline and object-size/scale evaluation",
    "files": [{"path": name, **meta} for name, meta in expected.items()],
    "labels": {"url": labels_url, "sha256": hashlib.sha256(labels_path.read_bytes()).hexdigest()},
}
(data_root / "download-manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
transfer.manifest = manifest
transfer.cache = archives
for name, meta in expected.items():
    path = transfer.download_shard({"path": name, **meta}, workers=12)
    with path.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    with path.open("rb") as f:
        md5 = hashlib.file_digest(f, "md5").hexdigest()
    if sha != meta["sha256"] or md5 != meta["md5"]:
        raise RuntimeError(f"Archive verification failed: {name}")
    print("OFFICIAL_MD5_VERIFIED", name, md5, flush=True)
print("DOWNLOADS_COMPLETE", flush=True)
