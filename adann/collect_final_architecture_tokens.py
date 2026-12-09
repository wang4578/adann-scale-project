import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import warnings

import numpy as np
import torch

from collect_architecture_trace import initialize
from evaluate_adaptive_readouts import read_json, write_json
from evaluate_full_second96 import load_index
from evaluate_learned_scale import build_batches, sha256
from evaluate_rgb_scale import forward
from train_architecture_gate import trace_sections


def final_tokens(model, state):
    with torch.autocast(device_type=state.device.type, enabled=state.is_cuda):
        hidden = model.policy_net_classifier_list[3](state)
        return model.policy_net_norm[4](hidden)


def state_bank(args, models, ids):
    for section, data in trace_sections(args.trace, ids, ("before", "delta", "heads")):
        model, device = models[(section.start // 1024) % len(models)]
        states, delta = data["before"], data["delta"]
        vectors = []
        with torch.inference_mode():
            for start in range(0, len(states), 64):
                batch = slice(start, start + 64)
                state = delta[batch].to(device) + states[batch].to(device)
                tokens = final_tokens(model, state)
                with torch.autocast(device_type=device.type, enabled=True):
                    predicted = model.policy_net_head[4](model.policy_net_pre_logits(
                        model.policy_net_avgpool(tokens.transpose(1, 2)).flatten(1))).float().cpu()
                torch.testing.assert_close(predicted, data["heads"][batch, 4], atol=0, rtol=0)
                vectors.append(tokens.to(torch.float16).cpu().numpy())
        yield section, ids[section], np.concatenate(vectors)


def extra_partition(model, device, batches):
    cache = []

    def capture(module, inputs, current):
        cache.append(current.to(torch.float16).cpu().numpy())

    register = model.policy_net_norm[4].register_forward_hook(capture)
    try:
        with torch.inference_mode():
            for _, images in batches:
                current = forward(model, images.to(device), 4, device)
                assert len(current["actions"]) == 4
    finally:
        register.remove()
    return np.concatenate(cache)


def extra_bank(args, models, rows, ids):
    for start in range(0, len(rows), 512):
        section = slice(start, min(start + 512, len(rows)))
        paths = [args.extra / row["relative_path"] for row in rows[section]]
        batches = build_batches(paths, 64)
        count = min(len(models), len(batches))
        cuts = np.linspace(0, len(batches), count + 1, dtype=int)
        with ThreadPoolExecutor(max_workers=count) as pool:
            tasks = [pool.submit(extra_partition, model, device, batches[left:right])
                     for (model, device), left, right in zip(models, cuts, cuts[1:])]
            tokens = np.concatenate([job.result() for job in tasks])
        yield section, ids[section], tokens


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--kind", choices=("validation", "extra"), required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--extra", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--devices", type=int, default=1)
    args = parser.parse_args()
    if not 1 <= args.devices <= torch.cuda.device_count():
        parser.error("Requested devices are not CUDA-visible")
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", message="Default grid_sample")
    torch.set_num_threads(4)
    args.out.mkdir(parents=True, exist_ok=True)
    target = args.out / args.kind
    target.mkdir(parents=True, exist_ok=True)
    index = args.data / "validation-index.jsonl" if args.kind == "validation" else args.extra / "training-index.json"
    rows = load_index(index) if args.kind == "validation" else read_json(index)
    ids = np.asarray([row["validation_id"] for row in rows], dtype=np.int32) if args.kind == "validation" else np.arange(len(rows), dtype=np.int32)
    width = read_json(args.trace / "config.json")["width"] if args.kind == "validation" else 512
    config = {"n": len(rows), "width": width, "kind": args.kind, "index_sha256": sha256(index),
              "checkpoint_sha256": sha256(args.checkpoint), "collector_sha256": sha256(Path(__file__))}
    conf = target / "config.json"
    marker = target / "complete.json"
    if conf.exists() and read_json(conf) != config:
        raise ValueError("Existing final tokens have different provenance")
    if marker.exists():
        if read_json(marker)["n"] != len(rows):
            raise ValueError("Inconsistent completed token file")
        return
    write_json(conf, config)
    devices = [torch.device(f"cuda:{i}") for i in range(args.devices)]
    models = [(initialize(args.checkpoint, device), device) for device in devices]
    packages = state_bank(args, models, ids) if args.kind == "validation" else extra_bank(args, models, rows, ids)
    for region, subset, tokens in packages:
        path = target / f"tokens-{region.start // width:03d}.npz"
        staged = path.with_suffix(".staged")
        with staged.open("wb") as stream:
            np.savez(stream, ids=subset, tokens=tokens)
        staged.replace(path)
        print(f"FINAL_TOKENS {args.kind} {region.stop}/{len(rows)}", flush=True)
    write_json(marker, {"n": len(rows)})


if __name__ == "__main__":
    main()
