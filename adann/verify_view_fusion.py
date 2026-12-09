import argparse
from pathlib import Path
import warnings

import numpy as np
import torch

from evaluate_adaptive_readouts import read_json, write_json
from evaluate_full_second96 import load_index
from evaluate_learned_scale import build_batches
from evaluate_rgb_scale import MODEL_CONFIG, forward, sha256
from evaluate_view_fusion import decide, predict
from models.dynamic_deitS import dynamic_deitS


def results_for_file(path, width, ids):
    with np.load(path, allow_pickle=False) as data:
        np.testing.assert_array_equal(data["ids"][:width], ids)
        return data["logits"][:width]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--mirror", type=Path, required=True)
    parser.add_argument("--frozen", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", message="Default grid_sample")
    torch.set_num_threads(4)
    original_config = read_json(args.original / "config.json")
    mirror_config = read_json(args.mirror / "config.json")
    frozen = read_json(args.frozen)
    index = args.data / "validation-index.jsonl"
    provenance = frozen["provenance"]
    if provenance["original"] != original_config or provenance["mirror"] != mirror_config:
        raise ValueError("Readout caches differ from the frozen evaluation")
    if sha256(args.checkpoint) != original_config["checkpoint_sha256"]:
        raise ValueError("Checkpoint differs from the cached forward pass")
    if sha256(index) != original_config["dataset_index_sha256"]:
        raise ValueError("Live inference must use the cached ImageNet index")
    rows = load_index(index)
    winners = [next(trial for trial in frozen["grid"][family] if trial["name"] == name)
               for family, name in frozen["winners"].items()]
    checks = {trial["name"]: {"images": 0, "top1_disagreements": 0, "max_abs_score_delta": 0}
              for trial in winners}
    model = dynamic_deitS(**MODEL_CONFIG).eval().to("cuda:0")
    weights = torch.load(args.checkpoint, map_location="cpu", weights_only=True)["model"]
    model.load_state_dict(weights, strict=True)
    batch = original_config["batch_size"]
    device = torch.device("cuda:0")
    for shard_no in (0, 19, 45):
        start = shard_no * original_config["shard_size"]
        subset = rows[start:start + batch]
        ids = [row["validation_id"] for row in subset]
        shards = [results_for_file(path / f"shard-{shard_no:03d}.npz", batch, ids)
                  for path in (args.original, args.mirror)]
        (_, images), = build_batches([args.data / row["relative_path"] for row in subset], batch)
        images = images.to(device)
        cache = torch.from_numpy(np.concatenate(shards, 1))
        for view, source in enumerate((images, images.flip(-1))):
            for count in sorted({trial["steps"][view] for trial in winners if view < len(trial["steps"])}):
                result = forward(model, source, count, device)
                raw = [result["x_glance"][0], *result["x_focus"], result["outputs_reg_focus_net"]]
                heads = [*range(count + 1), 5]
                torch.testing.assert_close(torch.stack(raw, dim=1).float().cpu(),
                                           torch.from_numpy(shards[view][:, heads]), atol=0, rtol=0)
        for trial in winners:
            actual = predict(model, images, trial).cpu()
            expected = decide(cache[:, trial["heads"]], trial)
            entry = checks[trial["name"]]
            entry["images"] += batch
            entry["top1_disagreements"] += int((actual.argmax(1) != expected.argmax(1)).sum())
            entry["max_abs_score_delta"] = max(entry["max_abs_score_delta"], (actual - expected).abs().max().item())
    if any(entry["top1_disagreements"] for entry in checks.values()):
        raise RuntimeError(f"Live predictions disagree with cached predictions: {checks}")
    write_json(args.out, {"prefix_heads_exact": True, "checks": checks, "gpu": torch.cuda.get_device_name(device),
                          "frozen_sha256": sha256(args.frozen)})
    print(checks, flush=True)


if __name__ == "__main__":
    main()
