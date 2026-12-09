import argparse
from contextlib import contextmanager
from pathlib import Path
import warnings

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from distill_architecture_readout import dump_results, load_comparisons
from evaluate_adaptive_readouts import read_json, score, split_masks, write_json
from evaluate_full_second96 import load_index
from evaluate_learned_scale import build_batches, sha256
from evaluate_rgb_scale import MODEL_CONFIG
from evaluate_tight_views import previous_scheme
from evaluate_view_fusion import current_plan, validate_cache
from models.dynamic_deitS import dynamic_deitS
from train_native_recurrent_architecture import data_effects, decoded, infer


class LowRankLinear(nn.Module):
    def __init__(self, base, rank):
        super().__init__()
        self.base = base
        self.reduce = nn.Linear(base.in_features, rank, bias=False, device=base.weight.device)
        self.expand = nn.Linear(rank, base.out_features, bias=False, device=base.weight.device)
        nn.init.zeros_(self.expand.weight)

    def forward(self, values):
        return self.base(values) + self.expand(self.reduce(values))

    @torch.no_grad()
    def merge(self, strength):
        prior = self.base.weight.detach().clone()
        self.base.weight.copy_(prior + strength * (self.expand.weight @ self.reduce.weight))
        return prior


def create_model(args, device):
    model = dynamic_deitS(**MODEL_CONFIG).eval()
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)["model"]
    model.load_state_dict(state, strict=True)
    model.requires_grad_(False).to(device)
    names = []
    for name, layer in model.named_modules():
        if not isinstance(layer, nn.Linear):
            continue
        segments = name.split(".")
        is_local = (segments[0] == "focus_net" and len(segments) == 5 and segments[1] == "blocks"
                    and int(segments[2]) >= 8 and segments[3:] in (["attn", "qkv"], ["mlp", "fc2"]))
        is_readout = segments[0] == "policy_net_head" and segments[-1] in ("3", "4")
        if is_local or is_readout:
            names.append(name)
    expected = 10
    if len(names) != expected:
        raise RuntimeError(f"Expected {expected} projection layers, found {names}")
    adapters = {}
    for name in names:
        parent, _, key = name.rpartition(".")
        layer = model.get_submodule(parent)
        adapter = LowRankLinear(layer.get_submodule(key), args.rank)
        setattr(layer, key, adapter)
        adapters[name] = adapter
    return model, adapters


@contextmanager
def merged(model, adapters, strength):
    weights = {}
    with torch.no_grad():
        for name, layer in adapters.items():
            parent, _, key = name.rpartition(".")
            weights[name] = layer.merge(strength)
            setattr(model.get_submodule(parent), key, layer.base)
    try:
        yield
    finally:
        with torch.no_grad():
            for name, layer in adapters.items():
                parent, _, key = name.rpartition(".")
                layer.base.weight.copy_(weights[name])
                setattr(model.get_submodule(parent), key, layer)


def saveable(adapters):
    return {name: {"reduce": layer.reduce.weight.detach().cpu().clone(),
                   "expand": layer.expand.weight.detach().cpu().clone()}
            for name, layer in adapters.items()}


def restore(adapters, state):
    if set(adapters) != set(state):
        raise ValueError("The trained and current layers differ")
    with torch.no_grad():
        for name, layer in adapters.items():
            layer.reduce.weight.copy_(state[name]["reduce"])
            layer.expand.weight.copy_(state[name]["expand"])


def teacher_logits(value, scheme):
    value = value.float()
    if scheme["recipe"] in ("confidence_gate", "mean_probabilities"):
        return value.clamp_min(1e-12).log()
    return value


def distill(student, teacher, baseline, labels):
    temperature = 1.6
    log_student = (student / temperature).log_softmax(1)
    soft_teacher = (teacher / temperature).softmax(1)
    kl = F.kl_div(log_student, soft_teacher, reduction="none").sum(1) * temperature ** 2
    supervised = F.cross_entropy(student, labels, reduction="none")
    recovered = (teacher.argmax(1) == labels) & (baseline.argmax(1) != labels)
    helpful = (teacher.argmax(1) == labels).float()
    weights = 1 + 2 * recovered.float()
    soft_weight = 0.65 + 0.25 * helpful
    anchor = ((student - baseline).square() * baseline.softmax(1)).sum(1)
    return ((soft_weight * kl + (1 - soft_weight) * supervised) * weights).mean() + 0.08 * anchor.mean()


def train(args, rows, ids, labels, masks, single, teacher, configs, device, provenance):
    destination = args.out / "merged-frozen.pt"
    if destination.exists():
        raise FileExistsError(destination)
    paths, target, baseline, soft, extra = data_effects(args, rows, ids, labels, masks, single, teacher,
                                                        args.caches, configs, provenance)
    soft = teacher_logits(soft, teacher)
    if not torch.isfinite(soft).all():
        raise ValueError("Distillation targets contain non-finite values")
    calibration = [args.data / row["relative_path"] for row, keep in zip(rows, masks["calibration"], strict=True) if keep]
    truth = labels[masks["calibration"]]
    torch.manual_seed(551)
    model, adapters = create_model(args, device)
    params = [parameter for layer in adapters.values() for parameter in layer.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=0.0003, weight_decay=0.03)
    scaler = torch.amp.GradScaler("cuda", init_scale=128)
    with merged(model, adapters, 0):
        entry = score(infer(model, calibration, single, device), truth)
    history = [{"epoch": 0, "strength": 0.0, "calibration": entry}]
    winner = None
    print("MERGED_CAL", history[-1], flush=True)
    for epoch in range(1, args.epochs + 1):
        order = torch.randperm(len(paths))
        for step, chunk in enumerate(order.split(args.batch_size * 6), start=1):
            for positions, images in build_batches([paths[i] for i in chunk.tolist()], args.batch_size):
                selected = chunk[positions]
                optimizer.zero_grad(set_to_none=True)
                outputs = decoded(model, images.to(device), single)
                loss = distill(outputs, soft[selected].to(device), baseline[selected].to(device),
                               target[selected].to(device))
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(params, 0.7)
                scaler.step(optimizer)
                scaler.update()
            if step % 10 == 0 or step == 1:
                print(f"MERGED_TRAIN {epoch} {min(step*args.batch_size*6, len(paths))}/{len(paths)} {loss.item():.4f}",
                      flush=True)
        for strength in (0.25, 0.50, 1.0):
            with merged(model, adapters, strength):
                entry = score(infer(model, calibration, single, device), truth)
            trial = {"epoch": epoch, "strength": strength, "calibration": entry}
            history.append(trial)
            print("MERGED_CAL", trial, flush=True)
            if winner is None or trial_key(trial) > trial_key(winner):
                winner = {**trial, "weights": saveable(adapters)}
    if winner is None:
        raise ValueError("At least one training epoch is required")
    summary = {name: value for name, value in winner.items() if name != "weights"}
    torch.save({"provenance": provenance, "winner": winner}, destination)
    write_json(args.out / "merged-fit.json", {"provenance": provenance, "winner": summary, "trials": history,
                                            "external": extra, "parameters": sum(param.numel() for param in params),
                                            "layers": list(adapters)})
    print("MERGED_LOCK", summary, flush=True)


def trial_key(trial):
    return trial["calibration"]["hits1"], trial["calibration"]["hits5"], -trial["strength"], -trial["epoch"]


def evaluate(args, rows, ids, labels, masks, single, device, provenance):
    snapshot = args.out / "merged-frozen.pt"
    saved = torch.load(snapshot, map_location="cpu", weights_only=True)
    if saved["provenance"] != provenance:
        raise ValueError("The frozen model was selected under a different protocol")
    winner = saved["winner"]
    model, adapters = create_model(args, device)
    restore(adapters, winner["weights"])
    ranks = load_comparisons(args.comparisons, rows)
    result = []
    with merged(model, adapters, winner["strength"]):
        assert not any(isinstance(layer, LowRankLinear) for layer in model.modules())
        for start in range(0, len(rows), 1024):
            stop = min(len(rows), start + 1024)
            output = args.out / f"merged-{start // 1024:03d}.npz"
            if not output.is_file():
                predictions = infer(model, [args.data / row["relative_path"] for row in rows[start:stop]], single, device)
                with output.with_suffix(".partial").open("wb") as stream:
                    np.savez(stream, ids=ids[start:stop], predicted=predictions)
                output.with_suffix(".partial").replace(output)
            with np.load(output, allow_pickle=False) as block:
                np.testing.assert_array_equal(ids[start:stop], block["ids"])
                result.append(block["predicted"])
            print(f"MERGED_EVAL {stop}/{len(rows)}", flush=True)
    ranks["merged_distillation"] = np.concatenate(result)
    budgets = {name: {"full_forwards": 4 if name == "teacher" else 1,
                     "local_observations": 16 if name == "teacher" else 4} for name in ranks}
    budgets["merged_distillation"]["additional_inference_layers"] = 0
    dump_results(args, rows, labels, masks, ranks, budgets, {**provenance, "snapshot_sha256": sha256(snapshot)})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("fit", "evaluate"), required=True)
    for name in ("data", "extra", "checkpoint", "single", "teacher", "comparisons", "out", "manifest"):
        parser.add_argument(f"--{name}", type=Path, required=name != "manifest")
    parser.add_argument("--caches", type=Path, nargs=4, required=True)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=20)
    args = parser.parse_args()
    warnings.filterwarnings("ignore", message="Default grid_sample")
    torch.set_num_threads(4)
    index, seen = args.data / "validation-index.jsonl", args.data / "full_seen.txt"
    rows = load_index(index)
    ids = np.asarray([row["validation_id"] for row in rows], dtype=np.int32)
    labels = np.asarray([row["class_index"] for row in rows], dtype=np.int64)
    masks = split_masks(rows, seen)
    configs = [validate_cache(path, index, bool(i % 2), len(rows)) for i, path in enumerate(args.caches)]
    single = current_plan(read_json(args.single))
    teacher = previous_scheme(args.teacher)
    provenance = {name + "_sha256": sha256(getattr(args, name))
                  for name in ("checkpoint", "single", "teacher", "comparisons")}
    provenance.update(index_sha256=sha256(index), seen_sha256=sha256(seen), code_sha256=sha256(Path(__file__)),
                      extra_sha256=sha256(args.extra / "training-config.json"), epochs=args.epochs, rank=args.rank,
                      batch_size=args.batch_size, caches=configs, teacher_recipe=teacher["recipe"])
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    if args.phase == "fit":
        train(args, rows, ids, labels, masks, single, teacher, configs, device, provenance)
    else:
        evaluate(args, rows, ids, labels, masks, single, device, provenance)


if __name__ == "__main__":
    main()
