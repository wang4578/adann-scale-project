import argparse
from pathlib import Path

import numpy as np
import torch

from distill_architecture_readout import dump_results, load_comparisons, restore as restore_student, student_input
from evaluate_adaptive_readouts import optimize, read_json, score, split_masks, write_json
from evaluate_full_second96 import load_index
from evaluate_learned_scale import sha256
from evaluate_scale_views import combined_shards
from evaluate_tight_views import previous_scheme
from evaluate_view_fusion import current_plan, decide, validate_cache
from train_architecture_gate import trace_sections
from train_architecture_memory_embedding import EmbeddingMemory
from train_architecture_state_readout import StateReadout, token_sections
from train_architecture_targeted import objective
from train_global_architecture_memory import CrossReadout, spatial_sections


FIELDS = ("heads", "memory", "positions")


def model_from(module, state, device):
    module.load_state_dict({key: torch.tensor(value) for key, value in state.items()}, strict=True)
    return module.eval().to(device)


class Composite:
    def __init__(self, args, single, device):
        self.single = single
        self.device = device
        checkpoint = torch.load(args.checkpoint, weights_only=True, map_location="cpu")["model"]
        self.focus_weight = checkpoint["focus_net.head.weight"].float().to(device)
        self.focus_bias = checkpoint["focus_net.head.bias"].float().to(device)
        self.local_weight = checkpoint["policy_net_head.4.weight"].float().to(device)
        del checkpoint
        kd = torch.load(args.student, weights_only=True, map_location="cpu")["frozen"]["distilled"]
        self.student = restore_student(kd).eval().to(device), kd["strength"]
        embedding = torch.load(args.embedding, weights_only=True, map_location="cpu")["variants"]["feature_adapter"]
        self.memory = model_from(EmbeddingMemory(True), embedding["state"], device), embedding["strength"]
        state = torch.load(args.state, weights_only=True, map_location="cpu")["selected"]["state_adapter"]
        self.state = model_from(StateReadout(state["mode"]), state["state"], device), state["scale"]
        cross = torch.load(args.cross, weights_only=True, map_location="cpu")["variants"]["cross_memory"]
        self.cross = model_from(CrossReadout(cross["mode"]), cross["state"], device), cross["gain"]

    @torch.no_grad()
    def scores(self, heads, memory, positions, tokens, spatial):
        base = decide(heads, self.single).clamp_min(1e-12).log()
        kd, kd_s = self.student
        emb, emb_s = self.memory
        local, local_s = self.state
        cross, cross_s = self.cross
        versions = (
            kd(*student_input(heads, self.single), kd_s),
            emb(base.exp(), heads, memory, positions, self.focus_weight, self.focus_bias, emb_s),
            local(heads, tokens, self.local_weight, self.single, local_s),
            cross(heads, tokens, spatial, self.focus_weight, self.single, cross_s),
        )
        matrix = torch.stack([base, *versions], 1).log_softmax(2)
        best, indices = matrix.topk(2, dim=2)
        entropy = -(matrix.exp() * matrix).sum(2)
        agreement = (indices[:, :, 0] == indices[:, :1, 0]).float()
        inputs = torch.cat((best[:, :, 0], best[:, :, 0] - best[:, :, 1], entropy, agreement), 1)
        return matrix[:, 0], (matrix[:, 1:] - matrix[:, :1]).clamp(-3, 3), inputs


def iter_experts(args, ids, composite):
    readouts = trace_sections(args.trace, ids, FIELDS)
    state = token_sections(args.tokens / "validation", ids)
    global_maps = spatial_sections(args.spatial / "validation", ids)
    for (region, fields), (same, tokens), (again, spatial) in zip(readouts, state, global_maps, strict=True):
        if region != same or region != again:
            raise ValueError("The architecture components have different image orders")
        chunks = []
        for offset in range(0, len(tokens), 128):
            part = slice(offset, offset + 128)
            inputs = [fields[key][part].to(composite.device) for key in FIELDS]
            response = composite.scores(*inputs, tokens[part].to(composite.device), spatial[part].to(composite.device))
            chunks.append(tuple(x.cpu() for x in response))
        yield region, tuple(torch.cat(column) for column in zip(*chunks))


def combination(base, residual, markers, plan):
    if plan["method"] == "sum":
        weights = base.new_tensor(plan["weights"])
        change = torch.einsum("nsc,s->nc", residual, weights)
    else:
        center = base.new_tensor(plan["feature_center"])
        scale = base.new_tensor(plan["feature_scale"])
        normalized = (markers - center) / scale
        coefficients = base.new_tensor(plan["matrix"])
        intercept = base.new_tensor(plan["bias"])
        weights = (normalized @ coefficients + intercept).sigmoid() * plan["range"]
        change = torch.einsum("nsc,ns->nc", residual, weights)
    return base + plan["strength"] * change


def freeze(args, ids, labels, masks, composite, teacher, cfgs, provenance):
    fit, cal = masks["fit"], masks["calibration"]
    use = fit | cal
    base, residual, meta = [], [], []
    for section, bank in iter_experts(args, ids, composite):
        for queue, values in zip((base, residual, meta), bank, strict=True):
            queue.append(values[use[section]])
        print(f"JOINT_FEATURES {section.stop}/{len(ids)}", flush=True)
    b, r, x = (torch.cat(items) for items in (base, residual, meta))
    fitting = fit[use]
    validation = cal[use]
    y = torch.from_numpy(labels[fit])
    teacher_parts = []
    for region, heads, _ in combined_shards(args.caches, ids, cfgs):
        scores = torch.from_numpy(heads[fit[region]])
        teacher_parts.append(decide(scores[:, teacher["heads"]], teacher))
    guide = torch.cat(teacher_parts)
    a, d, m = b[fitting], r[fitting], x[fitting]
    center = m.mean(0)
    deviation = m.std(0).clamp_min(0.02)
    scaled = (m - center) / deviation
    plans = []
    for amplitude in (.5, 1., 1.5, 2.):
        plans.append({"method": "sum", "weights": [1.] * d.shape[1], "strength": amplitude})
        plans.append({"method": "sum", "weights": [1., 1., 1., 0.], "strength": amplitude})
    for strength in (.6, 1., 1.4):
        width, experts = scaled.shape[1], d.shape[1]

        def objective_value(parameter):
            matrix = parameter[:-1]
            bias = parameter[-1]
            weights = (scaled @ matrix + bias).sigmoid() * 1.6
            prediction = a + strength * torch.einsum("nsc,ns->nc", d, weights)
            return objective(prediction, guide, y, a, "uniform") + 0.02 * matrix.square().sum() + 0.002 * bias.square().mean()

        initial = torch.zeros(width + 1, experts, requires_grad=True)
        learned = optimize(initial, objective_value)
        for step in (.5, 1.):
            plans.append({"method": "gate", "feature_center": center.tolist(), "feature_scale": deviation.tolist(),
                          "matrix": learned[:-1].tolist(), "bias": learned[-1].tolist(),
                          "range": 1.6, "strength": step * strength})
    for element in plans:
        results = combination(b[validation], r[validation], x[validation], element).topk(5, 1).indices.numpy()
        element["calibration"] = score(results, labels[cal])
        print("JOINT", element["method"], element["strength"], element["calibration"], flush=True)
    winner = max(plans, key=lambda proposal: proposal["calibration"]["hits1"])
    write_json(args.out / "joint-frozen.json", {"provenance": provenance, "trials": plans, "winner": winner})


def evaluate(args, rows, ids, labels, masks, composite, provenance):
    path = args.out / "joint-frozen.json"
    frozen = read_json(path)
    if frozen["provenance"] != provenance:
        raise ValueError("The joint readout changed after the selection phase")
    compare = load_comparisons(args.comparisons, rows)
    result = np.empty((len(rows), 5), dtype=np.int16)
    for region, data in iter_experts(args, ids, composite):
        result[region] = combination(*data, frozen["winner"]).topk(5, 1).indices.numpy()
        print(f"JOINT_EVAL {region.stop}/{len(rows)}", flush=True)
    compare["joint_readout"] = result
    budget = {name: {"full_forwards": 4 if name == "teacher" else 1, "local_observations": 16 if name == "teacher" else 4}
              for name in compare}
    dump_results(args, rows, labels, masks, compare, budget, {**provenance, "snapshot_sha256": sha256(path)})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("fit", "evaluate"), required=True)
    for key in ("data", "trace", "tokens", "spatial", "checkpoint", "single", "teacher", "comparisons",
                "student", "embedding", "state", "cross", "out"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--caches", nargs=4, type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    index, seen = args.data / "validation-index.jsonl", args.data / "full_seen.txt"
    rows = load_index(index)
    ids = np.asarray([row["validation_id"] for row in rows], dtype=np.int32)
    labels = np.asarray([row["class_index"] for row in rows], dtype=np.int64)
    masks = split_masks(rows, seen)
    single, teacher = current_plan(read_json(args.single)), previous_scheme(args.teacher)
    configs = [validate_cache(path, index, bool(i % 2), len(rows)) for i, path in enumerate(args.caches)]
    provenance = {key: sha256(getattr(args, key)) for key in ("checkpoint", "single", "teacher", "comparisons",
                                                            "student", "embedding", "state", "cross")}
    provenance.update({"index": sha256(index), "seen": sha256(seen), "code": sha256(Path(__file__))})
    args.out.mkdir(parents=True, exist_ok=True)
    composite = Composite(args, single, torch.device("cuda:0"))
    if args.phase == "fit":
        freeze(args, ids, labels, masks, composite, teacher, configs, provenance)
    else:
        evaluate(args, rows, ids, labels, masks, composite, provenance)


if __name__ == "__main__":
    main()
