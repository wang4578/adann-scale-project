import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import warnings

import numpy as np
import torch
from torch.nn.functional import adaptive_avg_pool2d

from evaluate_adaptive_readouts import read_json, write_json
from evaluate_full_second96 import load_index
from evaluate_learned_scale import build_batches, sha256
from evaluate_rgb_scale import MODEL_CONFIG, forward
from models.dynamic_deitS import dynamic_deitS


def spatial_pool(tokens, crop_grid):
    side = crop_grid.shape[1]
    channels = tokens.shape[-1]
    token_grid = tokens.reshape(-1, side, side, channels).permute(0, 3, 1, 2)
    memory = adaptive_avg_pool2d(token_grid, (2, 2)).flatten(2).transpose(1, 2)
    positions = adaptive_avg_pool2d(crop_grid.permute(0, 3, 1, 2), (2, 2)).flatten(2).transpose(1, 2)
    return memory, positions


class TracedDeiTS(dynamic_deitS):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.gate = None

    def forward_backbone(self, imgs, seq_l=4, ppo_std_this_iter=None):
        self.observation_memory = []
        self.observation_positions = []
        self.last_update = None
        result = super().forward_backbone(imgs, seq_l=seq_l, ppo_std_this_iter=ppo_std_this_iter)
        result["memory"] = torch.stack(self.observation_memory, dim=1)
        result["positions"] = torch.stack(self.observation_positions, dim=1)
        result["last_update"] = self.last_update
        return result

    def update_observation(self, state, delta, local_tokens, crop_grid, step):
        with torch.autocast(device_type=state.device.type, enabled=False):
            memory, position = spatial_pool(self.focus_net.norm(local_tokens.float()), crop_grid.float())
        self.observation_memory.append(memory.to(torch.float16))
        self.observation_positions.append(position)
        if step == 3:
            self.last_update = (state, delta)
            if self.gate is not None:
                return self.gate(state, delta)
        return super().update_observation(state, delta, local_tokens, crop_grid, step)


def initialize(checkpoint, device):
    model = TracedDeiTS(**MODEL_CONFIG).eval().to(device)
    model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu")["model"], strict=True)
    model.requires_grad_(False)
    return model


def score_heads(result):
    return torch.stack([*result["x_glance"], *result["x_focus"], result["outputs_reg_focus_net"]], 1).float()


def encode_partition(model, device, batches):
    outputs = []
    for _, images in batches:
        with torch.inference_mode():
            result = forward(model, images.to(device), 4, device)
            before, delta = result["last_update"]
            heads = score_heads(result)
            native = [*result["x_glance"], *result["x_focus"], result["outputs_reg_focus_net"]]
            ranks = torch.stack([head.topk(5, dim=1).indices for head in native], 1).to(torch.int16)
            actions = torch.stack(result["actions"], 1).float()
            outputs.append({"before": before.cpu().numpy(), "delta": delta.cpu().numpy(),
                            "memory": result["memory"].cpu().numpy(), "positions": result["positions"].cpu().numpy(),
                            "heads": heads.cpu().numpy(), "ranks": ranks.cpu().numpy(),
                            "actions": actions.cpu().numpy()})
    return outputs


def collect_parts(models, batches):
    workers = min(len(models), len(batches))
    cuts = np.linspace(0, len(batches), workers + 1, dtype=int)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(encode_partition, model, device, batches[left:right])
                for (model, device), left, right in zip(models, cuts, cuts[1:])]
        records = [record for task in jobs for record in task.result()]
    return {key: np.concatenate([part[key] for part in records]) for key in records[0]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--devices", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    if not 1 <= args.devices <= torch.cuda.device_count():
        parser.error("CUDA-visible devices do not match the requested devices")
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", message="Default grid_sample")
    torch.set_num_threads(4)
    index = args.data / "validation-index.jsonl"
    rows = load_index(index)
    args.out.mkdir(parents=True, exist_ok=True)
    width = args.batch_size * 16
    config = {"n": len(rows), "batch_size": args.batch_size, "width": width, "steps": 4,
              "index_sha256": sha256(index), "checkpoint_sha256": sha256(args.checkpoint), "torch": torch.__version__,
              "model_sha256": sha256(Path(__file__).with_name("models") / "dynamic_deitS.py"),
              "collector_sha256": sha256(Path(__file__)), "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}
    metadata = args.out / "config.json"
    if metadata.exists() and read_json(metadata) != config:
        raise ValueError("Existing traces use a different configuration")
    write_json(metadata, config)
    models = []
    for i in range(args.devices):
        device = torch.device(f"cuda:{i}")
        models.append((initialize(args.checkpoint, device), device))
    for start in range(0, len(rows), width):
        section = rows[start:start + width]
        expected = np.asarray([row["validation_id"] for row in section], dtype=np.int32)
        path = args.out / f"trace-{start // width:03d}.npz"
        if not path.exists():
            images = [args.data / row["relative_path"] for row in section]
            data = collect_parts(models, build_batches(images, args.batch_size))
            staged = path.with_suffix(".staged")
            with staged.open("wb") as stream:
                np.savez(stream, ids=expected, **data)
            staged.replace(path)
        with np.load(path, allow_pickle=False) as source:
            np.testing.assert_array_equal(source["ids"], expected)
        print(f"TRACE {start + len(section)}/{len(rows)}", flush=True)
    write_json(args.out / "complete.json", {"n": len(rows)})


if __name__ == "__main__":
    main()
