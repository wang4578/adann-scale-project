import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

root = Path(__file__).resolve().parent
repo = root / "adann-scale-project"
data_root = root / "data" / "imagenet"
sys.path.insert(0, str(repo / "adann"))
sys.path.insert(0, str(repo / "adann" / "models"))
from dataset_utils import build_dataset

summary = json.loads((data_root / "ready-summary.json").read_text(encoding="utf-8"))
records = {
    record["filename"]: record
    for record in (
        json.loads(line)
        for line in (data_root / "validation-index.jsonl").open(encoding="utf-8")
    )
}
args = SimpleNamespace(
    data_set="IMNET",
    data_path=str(data_root),
    input_size=288,
    crop_pct=0.925,
    imagenet_default_mean_and_std=True,
)
dataset, num_classes = build_dataset(False, args)
if len(dataset) != 50000 or num_classes != 1000:
    raise RuntimeError("Shared repository cannot load all validation images")
labels = (data_root / "validation_synset_labels.txt").read_text().splitlines()
if dataset.classes != sorted(set(labels)):
    raise RuntimeError("ImageFolder class ordering differs")
for path, label in dataset.samples:
    record = records[Path(path).name]
    if record["class_index"] != label:
        raise RuntimeError(f"Incorrect class assignment: {path}")
samples = []
for index in (0, 25000, 49999):
    image, label = dataset[index]
    if list(image.shape) != [3, 288, 288] or not torch.isfinite(image).all():
        raise RuntimeError("Invalid preprocessed sample")
    samples.append({
        "index": index,
        "filename": Path(dataset.samples[index][0]).name,
        "label": label,
        "shape": list(image.shape),
    })
git_status = subprocess.check_output(
    ["git", "-C", str(repo), "status", "--porcelain"], text=True, encoding="utf-8"
).strip()
commit = subprocess.check_output(
    ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True, encoding="utf-8"
).strip()
if git_status:
    raise RuntimeError("Shared source checkout has unexpected modifications")
report = {
    "shared_repository": str(repo),
    "commit": commit,
    "git_clean": True,
    "validation_images": len(dataset),
    "class_count": num_classes,
    "all_imagefolder_labels_verified": True,
    "sampled_real_preprocessing": samples,
    "torch": torch.__version__,
    "cuda_available": torch.cuda.is_available(),
    "data_summary": str(data_root / "ready-summary.json"),
}
(data_root / "shared-repository-data-check.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
print("SHARED_REPOSITORY_DATA_VERIFIED", json.dumps(report), flush=True)
