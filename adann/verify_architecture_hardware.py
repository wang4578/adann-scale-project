import argparse
from pathlib import Path
import warnings

import numpy as np
import torch

from collect_architecture_trace import score_heads
from compose_architecture_readout import Composite, combination
from distill_architecture_readout import dump_results, load_comparisons
from evaluate_adaptive_readouts import read_json, split_masks
from evaluate_full_second96 import load_index
from evaluate_learned_scale import build_batches, sha256
from evaluate_native_joint_architecture import inference_setup
from evaluate_rgb_scale import MODEL_CONFIG, forward
from evaluate_view_fusion import current_plan, decide
from models.dynamic_deitS import dynamic_deitS


def main():
    parser = argparse.ArgumentParser()
    for name in ("data", "index", "seen", "checkpoint", "single", "recurrent", "joint", "student", "embedding",
                 "state", "cross", "comparisons", "manifest", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", message="Default grid_sample")
    torch.set_num_threads(4)
    rows = load_index(args.index)
    source = load_index(args.data / "validation-index.jsonl")
    if any((a["filename"], a["class_index"]) != (b["filename"], b["class_index"])
           for a, b in zip(rows, source, strict=True)):
        raise ValueError("The local ImageNet index differs from the experiment")
    labels = np.asarray([row["class_index"] for row in rows], dtype=np.int32)
    masks = split_masks(rows, args.seen)
    prior = load_comparisons(args.comparisons, rows)
    device = torch.device("cuda:0")
    baseline = dynamic_deitS(**MODEL_CONFIG).eval()
    baseline.load_state_dict(torch.load(args.checkpoint, weights_only=True, map_location="cpu")["model"], strict=True)
    baseline.requires_grad_(False).to(device)
    joint = inference_setup(args, device)
    single = current_plan(read_json(args.single))
    composer = Composite(args, single, device)
    method = read_json(args.joint)["winner"]
    args.out.mkdir(parents=True, exist_ok=True)
    collected = []
    names = ("original", "baseline", "recurrent", "recurrent_joint")
    with torch.inference_mode():
        for start in range(0, len(rows), 1024):
            stop = min(start + 1024, len(rows))
            paths = [args.data / row["relative_path"] for row in source[start:stop]]
            predictions = []
            for _, tensor in build_batches(paths, args.batch_size):
                images = tensor.to(device)
                old = forward(baseline, images, 4, device)
                new = forward(joint, images, 4, device)
                if len(old["actions"]) != 4 or len(new["actions"]) != 4:
                    raise ValueError("Unexpected number of observations")
                old_heads, new_heads = score_heads(old), score_heads(new)
                parts = composer.scores(new_heads, new["memory"], new["positions"], new["tokens"], new["spatial"])
                logits = (old_heads[:, 4], decide(old_heads, single), decide(new_heads, single),
                          combination(*parts, method))
                predictions.append(torch.stack([out.topk(5, 1).indices for out in logits], 1).to(torch.int16).cpu().numpy())
            chunk = np.concatenate(predictions)
            collected.append(chunk)
            print(f"LOCAL_FULL {stop}/{len(rows)}", flush=True)
    outputs = np.concatenate(collected)
    ranks = {name: outputs[:, i] for i, name in enumerate(names)}
    provenance = {name: sha256(getattr(args, name)) for name in
                  ("index", "seen", "checkpoint", "single", "recurrent", "joint", "student", "embedding",
                   "state", "cross", "comparisons")}
    provenance.update(device=torch.cuda.get_device_name(device), torch=str(torch.__version__),
                      local_index=sha256(args.data / "validation-index.jsonl"),
                      aes_baseline_top1_rank_disagreements=int((ranks["baseline"][:, 0] != prior["baseline"][:, 0]).sum()))
    budget = {name: {"full_forwards": 1, "local_observations": 4} for name in ranks}
    dump_results(args, rows, labels, masks, ranks, budget, provenance)


if __name__ == "__main__":
    main()
