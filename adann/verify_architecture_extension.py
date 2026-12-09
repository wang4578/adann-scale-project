import argparse
from pathlib import Path
import warnings

import numpy as np
import torch

from collect_architecture_trace import initialize, score_heads
from evaluate_adaptive_readouts import read_json, write_json
from evaluate_full_second96 import load_index
from evaluate_learned_scale import build_batches, sha256
from evaluate_rgb_scale import forward
from evaluate_view_fusion import current_plan, decide
from train_architecture_memory_embedding import EmbeddingMemory
from train_architecture_state_readout import StateReadout
from train_architecture_targeted import open_module, pack
from train_global_architecture_memory import CrossReadout


def restore(module, params, device):
    module.load_state_dict({key: torch.tensor(value) for key, value in params.items()}, strict=True)
    return module.to(device).eval()


def load_candidates(args, device):
    variants = []
    if args.targeted:
        snapshot = torch.load(args.targeted, weights_only=True, map_location="cpu")
        for name, plan in snapshot["plans"].items():
            decoder = restore(open_module(plan["feature_mode"], plan["width"]), plan["state"], device)
            variants.append(("targeted", name, decoder, plan))
    if args.embedding:
        snapshot = torch.load(args.embedding, weights_only=True, map_location="cpu")
        for name, plan in snapshot["variants"].items():
            decoder = restore(EmbeddingMemory(plan["adapted"]), plan["state"], device)
            variants.append(("embedding", name, decoder, plan))
    if args.state:
        snapshot = torch.load(args.state, weights_only=True, map_location="cpu")
        for name, plan in snapshot["selected"].items():
            decoder = restore(StateReadout(plan["mode"]), plan["state"], device)
            variants.append(("state", name, decoder, plan))
    if args.cross:
        snapshot = torch.load(args.cross, weights_only=True, map_location="cpu")
        for name, plan in snapshot["variants"].items():
            decoder = restore(CrossReadout(plan["mode"]), plan["state"], device)
            variants.append(("cross", name, decoder, plan))
    return variants


def classify(kind, decoder, plan, trace, single, model):
    heads = trace["heads"]
    full_weight, full_bias = model.focus_net.head.weight, model.focus_net.head.bias
    if kind == "targeted":
        signal = pack(trace, single, (full_weight, full_bias), plan["feature_mode"])
        return decoder(*signal, plan["strength"])
    if kind == "embedding":
        return decoder(decide(heads, single), heads, trace["memory"], trace["positions"],
                       full_weight, full_bias, plan["strength"])
    if kind == "state":
        return decoder(heads, trace["tokens"], model.policy_net_head[4].weight, single, plan["scale"])
    return decoder(heads, trace["tokens"], trace["spatial"], full_weight, single, plan["gain"])


def main():
    parser = argparse.ArgumentParser()
    for key in ("data", "trace", "checkpoint", "single", "out", "tokens"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    for key in ("targeted", "embedding", "state", "cross", "spatial"):
        parser.add_argument(f"--{key}", type=Path)
    args = parser.parse_args()
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", message="Default grid_sample")
    torch.set_num_threads(4)
    device = torch.device("cuda:0")
    config = read_json(args.trace / "config.json")
    index = args.data / "validation-index.jsonl"
    if sha256(args.checkpoint) != config["checkpoint_sha256"] or sha256(index) != config["index_sha256"]:
        raise ValueError("Live comparison inputs differ from the cached run")
    rows = load_index(index)
    single = current_plan(read_json(args.single))
    model = initialize(args.checkpoint, device)
    choices = load_candidates(args, device)
    checked = {}
    batch = config["batch_size"]
    for shard in (0, 19, 45):
        start = shard * config["width"]
        chosen = rows[start:start + batch]
        images = [args.data / row["relative_path"] for row in chosen]
        ids = [row["validation_id"] for row in chosen]
        with np.load(args.trace / f"trace-{shard:03d}.npz", allow_pickle=False) as data:
            np.testing.assert_array_equal(data["ids"][:batch], ids)
            reference = {key: torch.from_numpy(data[key][:batch]).to(device) for key in ("heads", "memory", "positions")}
        with np.load(args.tokens / "validation" / f"tokens-{shard:03d}.npz", allow_pickle=False) as data:
            np.testing.assert_array_equal(data["ids"][:batch], ids)
            reference["tokens"] = torch.from_numpy(data["tokens"][:batch]).to(device)
        if args.spatial:
            with np.load(args.spatial / "validation" / f"spatial-{shard:03d}.npz", allow_pickle=False) as data:
                np.testing.assert_array_equal(data["ids"][:batch], ids)
                reference["spatial"] = torch.from_numpy(data["vectors"][:batch]).to(device)
        state, global_map = [], []

        def receive(module, incoming, after):
            state.append(after.to(torch.float16))

        def full_tokens(module, incoming, after):
            side = int(after.shape[1] ** 0.5)
            grid = after.float().transpose(1, 2).reshape(len(after), -1, side, side)
            global_map.append(torch.nn.functional.adaptive_avg_pool2d(grid, (5, 5)).flatten(2).transpose(1, 2).half())

        hooks = [model.policy_net_norm[4].register_forward_hook(receive)]
        if args.spatial:
            hooks.append(model.focus_net.norm.register_forward_hook(full_tokens))
        try:
            (_, batch_images), = build_batches(images, batch)
            with torch.inference_mode():
                result = forward(model, batch_images.to(device), 4, device)
        finally:
            for handle in hooks:
                handle.remove()
        live = {"heads": score_heads(result), "memory": result["memory"], "positions": result["positions"], "tokens": state[0]}
        if args.spatial:
            live["spatial"] = global_map[0]
        assert len(result["actions"]) == 4
        for key, value in reference.items():
            torch.testing.assert_close(live[key], value, atol=0, rtol=0)
        with torch.inference_mode():
            for kind, name, module, plan in choices:
                actual = classify(kind, module, plan, live, single, model)
                cached = classify(kind, module, plan, reference, single, model)
                check = checked.setdefault(name, {"images": 0, "top1_disagreements": 0})
                check["images"] += len(actual)
                check["top1_disagreements"] += int((actual.argmax(1) != cached.argmax(1)).sum())
    result = {"observations_per_image": 4, "native_intermediates_exact": True, "checks": checked,
              "model_snapshots": {key: sha256(value) for key in ("targeted", "embedding", "state", "cross")
                                  if (value := getattr(args, key))}}
    write_json(args.out, result)
    print(result, flush=True)
    if any(value["top1_disagreements"] for value in checked.values()):
        raise RuntimeError("Replay differs from the live classification")


if __name__ == "__main__":
    main()
