import argparse
from itertools import product
from pathlib import Path
import warnings

import numpy as np
import torch
from torch.nn.functional import adaptive_avg_pool2d

from collect_architecture_trace import score_heads, spatial_pool
from compose_architecture_readout import Composite, combination
from distill_architecture_readout import dump_results, load_comparisons
from evaluate_adaptive_readouts import read_json, score, split_masks, write_json
from evaluate_full_second96 import load_index
from evaluate_learned_scale import build_batches, sha256
from evaluate_rgb_scale import MODEL_CONFIG, forward
from evaluate_view_fusion import current_plan
from train_native_recurrent_architecture import RecurrentDeiTS, RecurrentUpdate


class RecurrentMemory(RecurrentDeiTS):
    def __init__(self, **config):
        super().__init__(**config)
        self.focus_net.norm.register_forward_hook(self.full_map)
        self.policy_net_norm[4].register_forward_hook(self.last_tokens)

    def full_map(self, layer, inputs, result):
        if result.shape[1] != 100:
            return
        channels = result.shape[-1]
        spatial = result.float().transpose(1, 2).reshape(len(result), channels, 10, 10)
        self.spatial = adaptive_avg_pool2d(spatial, (5, 5)).flatten(2).transpose(1, 2).half()

    def last_tokens(self, layer, inputs, result):
        self.tokens = result.half()

    def forward_backbone(self, imgs, seq_l=4, ppo_std_this_iter=None):
        self.memories = []
        self.positions = []
        self.spatial = self.tokens = None
        values = super().forward_backbone(imgs, seq_l=seq_l, ppo_std_this_iter=ppo_std_this_iter)
        values["memory"] = torch.stack(self.memories, 1)
        values["positions"] = torch.stack(self.positions, 1)
        values["tokens"] = self.tokens
        values["spatial"] = self.spatial
        return values

    def update_observation(self, state, delta, local_tokens, crop_grid, step):
        with torch.autocast(device_type=state.device.type, enabled=False):
            memory, position = spatial_pool(self.focus_net.norm(local_tokens.float()), crop_grid.float())
        self.memories.append(memory.half())
        self.positions.append(position)
        return super().update_observation(state, delta, local_tokens, crop_grid, step)


def inference_setup(args, device):
    snapshot = torch.load(args.recurrent, weights_only=True, map_location="cpu")
    if snapshot["provenance"]["checkpoint_sha256"] != sha256(args.checkpoint):
        raise ValueError("The recurrent parameters require a different checkpoint")
    winner = snapshot["winner"]
    model = RecurrentMemory(**MODEL_CONFIG).eval().to(device)
    model.load_state_dict(torch.load(args.checkpoint, weights_only=True, map_location="cpu")["model"], strict=True)
    model.requires_grad_(False)
    model.readout_update = RecurrentUpdate(model.feature_in_chans).eval().to(device)
    model.readout_update.load_state_dict({key: torch.tensor(item) for key, item in winner["state"].items()})
    model.strength = winner["strength"]
    return model


def make_bank(args, model, composite, rows, device):
    paths = [args.data / row["relative_path"] for row in rows]
    bundles = []
    with torch.inference_mode():
        for _, tensor in build_batches(paths, 64):
            current = forward(model, tensor.to(device), 4, device)
            assert len(current["actions"]) == 4 and current["spatial"] is not None
            pieces = composite.scores(score_heads(current), current["memory"], current["positions"],
                                      current["tokens"], current["spatial"])
            bundles.append(tuple(x.cpu() for x in pieces))
    return tuple(torch.cat(field) for field in zip(*bundles))


def fit(args, rows, y, masks, model, composite, device, provenance):
    path = args.out / "recurrent-joint-frozen.json"
    if path.exists():
        raise FileExistsError("The native integrated decoder is already locked")
    choose = masks["calibration"]
    eligible = [row for row, keep in zip(rows, choose, strict=True) if keep]
    bank = make_bank(args, model, composite, eligible, device)
    trials = []
    for weights, scale in product(([0, 0, 0, 0], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0],
                                   [1, 1, 0, 0], [0, 1, 1, 0], [1, 1, 1, 0], [1, 1, 1, 1]), (.5, 1., 1.5)):
        plan = {"method": "sum", "weights": weights, "strength": scale}
        classes = combination(*bank, plan).topk(5, 1).indices.numpy()
        plan["calibration"] = score(classes, y[choose])
        trials.append(plan)
        print("NATIVE_JOINT", weights, scale, plan["calibration"], flush=True)
    winner = max(trials, key=lambda plan: (plan["calibration"]["hits1"], -sum(plan["weights"]), -plan["strength"]))
    write_json(path, {"provenance": provenance, "trials": trials, "winner": winner})
    print("NATIVE_JOINT_LOCK", winner, flush=True)


def evaluate(args, rows, ids, labels, masks, model, composite, device, provenance):
    path = args.out / "recurrent-joint-frozen.json"
    selection = read_json(path)
    if selection["provenance"] != provenance:
        raise ValueError("Inputs differ from the frozen native integrated decoder")
    winner = selection["winner"]
    results = []
    for start in range(0, len(ids), 1024):
        end = min(start + 1024, len(ids))
        section = rows[start:end]
        target = args.out / f"joint-{start//1024:03d}.npz"
        if not target.exists():
            evidence = make_bank(args, model, composite, section, device)
            predictions = combination(*evidence, winner).topk(5, 1).indices.numpy().astype(np.int16)
            staged = target.with_suffix(".staged")
            with staged.open("wb") as stream:
                np.savez(stream, ids=ids[start:end], ranks=predictions)
            staged.replace(target)
        with np.load(target, allow_pickle=False) as data:
            np.testing.assert_array_equal(data["ids"], ids[start:end])
            results.append(data["ranks"])
        print(f"NATIVE_JOINT_EVAL {end}/{len(ids)}", flush=True)
    ranks = load_comparisons(args.comparisons, rows)
    ranks["recurrent_joint"] = np.concatenate(results)
    budgets = {name: {"full_forwards": 4 if name == "teacher" else 1, "local_observations": 16 if name == "teacher" else 4}
               for name in ranks}
    dump_results(args, rows, labels, masks, ranks, budgets, {**provenance, "snapshot_sha256": sha256(path)})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("fit", "evaluate"), required=True)
    for name in ("data", "checkpoint", "single", "comparisons", "recurrent", "student", "embedding", "state", "cross", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    args = parser.parse_args()
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", message="Default grid_sample")
    torch.set_num_threads(4)
    index, seen = args.data / "validation-index.jsonl", args.data / "full_seen.txt"
    rows = load_index(index)
    ids = np.asarray([row["validation_id"] for row in rows], dtype=np.int32)
    labels = np.asarray([row["class_index"] for row in rows], dtype=np.int64)
    masks = split_masks(rows, seen)
    single = current_plan(read_json(args.single))
    device = torch.device("cuda:0")
    args.out.mkdir(parents=True, exist_ok=True)
    native, composite = inference_setup(args, device), Composite(args, single, device)
    provenance = {key: sha256(getattr(args, key)) for key in
                  ("checkpoint", "single", "comparisons", "recurrent", "student", "embedding", "state", "cross")}
    provenance.update({"index": sha256(index), "seen": sha256(seen), "code": sha256(Path(__file__))})
    if args.phase == "fit":
        fit(args, rows, labels, masks, native, composite, device, provenance)
    else:
        evaluate(args, rows, ids, labels, masks, native, composite, device, provenance)


if __name__ == "__main__":
    main()
