import argparse
import csv
import gzip
from pathlib import Path
import warnings

import numpy as np
import torch

from collect_architecture_trace import score_heads, spatial_pool
from distill_architecture_readout import dump_results, load_comparisons
from evaluate_adaptive_readouts import read_json, score, split_masks, write_json
from evaluate_full_second96 import load_index
from evaluate_learned_scale import build_batches, sha256
from evaluate_rgb_scale import MODEL_CONFIG, forward
from evaluate_view_fusion import current_plan, decide
from train_architecture_gate import trace_sections
from train_native_recurrent_architecture import RecurrentDeiTS, RecurrentUpdate


def early_features(glance, whole, tokens, coords, projection, weight, bias):
    pooled = tokens.float().mean(1)
    patch_logits = torch.nn.functional.linear(pooled, weight, bias)
    p = torch.stack((glance.float(), whole.float(), patch_logits), 1).softmax(2)
    top, labels = p.topk(2, dim=2)
    entropy = -(p * p.clamp_min(1e-12).log()).sum(2)
    agreement = (labels[:, :, 0] == labels[:, 1:2, 0]).float()
    summary = torch.nn.functional.layer_norm(pooled, (pooled.shape[-1],)) @ projection
    return torch.cat((top[:, :, 0], top[:, :, 0] - top[:, :, 1], entropy, agreement,
                      coords.mean(1), summary), 1)


def choose(operation, features):
    if operation["method"] == "margin":
        predicted = -features[:, 4]
    else:
        x = (features - features.new_tensor(operation["mean"])) / features.new_tensor(operation["std"])
        predicted = x @ features.new_tensor(operation["weights"])
    return predicted >= operation["threshold"]


class RoutedRecurrent(RecurrentDeiTS):
    def __init__(self, config, route, projection):
        super().__init__(**config)
        self.route = route
        self.register_buffer("projection", projection, persistent=False)
        self.policy_net_head[0].register_forward_hook(self.keep_glance)

    def keep_glance(self, module, inputs, outputs):
        self.glance = outputs

    def infer_focus_net_only(self, x):
        self.whole = super().infer_focus_net_only(x)
        return self.whole

    def update_observation(self, state, delta, local_tokens, crop_grid, step):
        if step == 0:
            with torch.autocast(device_type=state.device.type, enabled=False):
                tokens, xy = spatial_pool(self.focus_net.norm(local_tokens.float()), crop_grid.float())
                features = early_features(self.glance, self.whole, tokens.half(), xy, self.projection,
                                          self.focus_net.head.weight, self.focus_net.head.bias)
                self.enabled = choose(self.route, features)
        modified = self.readout_update(state, delta, step, self.strength)
        return torch.where(self.enabled[:, None, None], modified, delta + state)


def original_ranks(path, rows):
    with gzip.open(path, "rt", encoding="utf-8", newline="") as source:
        data = list(csv.DictReader(source))
    if len(data) != len(rows) or any(a["filename"] != b["filename"] for a, b in zip(data, rows, strict=True)):
        raise ValueError("Actual recurrent output differs from the validation image order")
    return np.asarray([[int(row[f"recurrent_rank{k}"]) for k in range(1, 6)] for row in data], dtype=np.int16)


def fit(args, rows, ids, labels, masks, projection, weight, bias, provenance):
    path = args.out / "recurrent-route-frozen.json"
    if path.exists():
        raise FileExistsError("The original route study is already locked")
    recorded = original_ranks(args.recurrent_predictions, rows)
    references = load_comparisons(args.comparisons, rows)
    use = masks["previously_used"]
    base, new = references["baseline"][use], recorded[use]
    truth = labels[use]
    fit, cal = masks["fit"][use], masks["calibration"][use]
    memories = []
    for span, data in trace_sections(args.trace, ids, ("heads", "memory", "positions")):
        take = use[span]
        heads = data["heads"][take]
        features = early_features(heads[:, 0], heads[:, 5], data["memory"][take, 0],
                                  data["positions"][take, 0], projection, weight, bias)
        memories.append(features)
    features = torch.cat(memories)
    mean, scale = features[fit].mean(0), features[fit].std(0).clamp_min(0.03)
    standardized = ((features - mean) / scale)
    before, after = base == truth[:, None], new == truth[:, None]
    gains = (after[:, 0].astype(np.float32) - before[:, 0].astype(np.float32))
    bonus = (after.any(1).astype(np.float32) - before.any(1).astype(np.float32))
    x = standardized[fit]
    trials = []
    for name, values in (("margin", gains), ("correct", gains), ("top5_aux", gains + 0.1 * bonus)):
        for penalty in ((0.15,) if name == "margin" else (0.03, 0.15)):
            centered = torch.from_numpy(values[fit] - values[fit].mean())
            weights = torch.linalg.solve(x.T @ x + penalty * len(x) * torch.eye(x.shape[1]), x.T @ centered)
            route_score = -features[:, 4] if name == "margin" else standardized @ weights
            for probability in (0.15, 0.30, 0.50, 0.70, 0.85, 1.0):
                threshold = torch.quantile(route_score[fit], 1 - probability).item() if probability < 1 else float(route_score.min() - 1)
                plan = {"method": name, "rate": probability, "penalty": penalty, "threshold": threshold,
                        "mean": mean.tolist(), "std": scale.tolist(), "weights": weights.tolist()}
                flag = choose(plan, features).numpy()
                chosen = np.where(flag[:, None], new, base)
                plan["calibration"] = score(chosen[cal], truth[cal])
                plan["calibration_updates"] = int(flag[cal].sum())
                trials.append(plan)
                print("ROUTE_REC", name, penalty, probability, plan["calibration"]["hits1"],
                      plan["calibration_updates"], flush=True)
    best = max(trials, key=lambda item: (item["calibration"]["hits1"], -item["calibration_updates"]))
    write_json(path, {"provenance": provenance, "trials": trials, "winner": best,
                      "calibration_baseline": score(base[cal], truth[cal]), "calibration_recurrent": score(new[cal], truth[cal]),
                      "calibration_oracle": float(100 * (before[cal, 0] | after[cal, 0]).mean())})
    print("ROUTE_REC_LOCK", best["method"], best["rate"], best["calibration"], flush=True)


def evaluate(args, rows, ids, labels, masks, single, projection, provenance):
    path = args.out / "recurrent-route-frozen.json"
    frozen = read_json(path)
    if frozen["provenance"] != provenance:
        raise ValueError("The input configuration differs from the locked route")
    device = torch.device("cuda:0")
    model = RoutedRecurrent(MODEL_CONFIG, frozen["winner"], projection).eval().to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True)["model"], strict=True)
    chosen = torch.load(args.recurrent, map_location="cpu", weights_only=True)["winner"]
    model.readout_update = RecurrentUpdate(model.feature_in_chans).to(device).eval()
    model.readout_update.load_state_dict({name: torch.tensor(values) for name, values in chosen["state"].items()})
    model.strength = chosen["strength"]
    predictions, flags = [], []
    for start in range(0, len(rows), 1024):
        section = rows[start:start + 1024]
        out = args.out / f"route-{start//1024:03d}.npz"
        if not out.exists():
            raw, active = [], []
            with torch.inference_mode():
                for _, batch in build_batches([args.data / item["relative_path"] for item in section], 64):
                    output = forward(model, batch.to(device), 4, device)
                    assert len(output["actions"]) == 4
                    head = decide(score_heads(output), single)
                    raw.append(head.topk(5, 1).indices.to(torch.int16).cpu().numpy())
                    active.append(model.enabled.cpu().numpy())
            temporary = out.with_suffix(".staged")
            with temporary.open("wb") as results:
                np.savez(results, ids=ids[start:start + len(section)], top=np.concatenate(raw),
                         routes=np.concatenate(active))
            temporary.replace(out)
        with np.load(out, allow_pickle=False) as snapshot:
            np.testing.assert_array_equal(snapshot["ids"], ids[start:start + len(section)])
            predictions.append(snapshot["top"])
            flags.append(snapshot["routes"])
        print(f"ROUTE_FULL {start+len(section)}/{len(rows)}", flush=True)
    references = load_comparisons(args.comparisons, rows)
    references["conditional_recurrent"] = np.concatenate(predictions)
    active = np.concatenate(flags)
    unchanged, updated = references["baseline"], original_ranks(args.recurrent_predictions, rows)
    switches = np.where(active[:, None], updated, unchanged)
    differences = int((references["conditional_recurrent"][:, 0] != switches[:, 0]).sum())
    budget = {name: {"local_observations": 16 if name == "teacher" else 4,
                     "full_forwards": 4 if name == "teacher" else 1} for name in references}
    budget["conditional_recurrent"].update({"with_recurrent_update": int(active.sum()),
                                            "counterfactual_top1_disagreements": differences})
    dump_results(args, rows, labels, masks, references, budget, {**provenance, "snapshot_sha256": sha256(path)})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("fit", "evaluate"), required=True)
    for key in ("data", "trace", "checkpoint", "recurrent", "recurrent_predictions", "single", "comparisons", "out"):
        parser.add_argument(f"--{key.replace('_', '-')}", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    args = parser.parse_args()
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", message="Default grid_sample")
    torch.set_num_threads(4)
    index, seen = args.data / "validation-index.jsonl", args.data / "full_seen.txt"
    rows = load_index(index)
    labels = np.asarray([row["class_index"] for row in rows], dtype=np.int64)
    ids = np.asarray([row["validation_id"] for row in rows], dtype=np.int32)
    masks = split_masks(rows, seen)
    single = current_plan(read_json(args.single))
    generator = torch.Generator().manual_seed(358)
    projection = torch.linalg.qr(torch.randn(384, 24, generator=generator)).Q
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)["model"]
    weight, bias = (checkpoint[f"focus_net.head.{key}"].float() for key in ("weight", "bias"))
    del checkpoint
    provenance = {key: sha256(getattr(args, key)) for key in ("checkpoint", "recurrent", "recurrent_predictions", "single", "comparisons")}
    provenance.update({"seen": sha256(seen), "index": sha256(index), "code": sha256(Path(__file__))})
    args.out.mkdir(parents=True, exist_ok=True)
    if args.phase == "fit":
        fit(args, rows, ids, labels, masks, projection, weight, bias, provenance)
    else:
        evaluate(args, rows, ids, labels, masks, single, projection, provenance)


if __name__ == "__main__":
    main()
