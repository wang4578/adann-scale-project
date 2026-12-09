import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn.functional import linear

from distill_architecture_readout import dump_results, load_comparisons, serialize
from evaluate_adaptive_readouts import read_json, score, split_masks, write_json
from evaluate_full_second96 import load_index
from evaluate_learned_scale import sha256
from evaluate_tight_views import previous_scheme
from evaluate_view_fusion import current_plan, decide, validate_cache
from train_architecture_gate import trace_sections
from train_architecture_targeted import FIELDS, objective, read_extra, train_sources


class EmbeddingMemory(nn.Module):
    def __init__(self, adapted):
        super().__init__()
        self.adapted = adapted
        self.delta = nn.Sequential(nn.Linear(384, 32, bias=False), nn.SiLU(), nn.Linear(32, 384, bias=False))
        nn.init.zeros_(self.delta[-1].weight)
        self.token = nn.Sequential(nn.Linear(6, 16), nn.SiLU(), nn.Linear(16, 1))
        self.gate = nn.Sequential(nn.Linear(11, 20), nn.SiLU(), nn.Linear(20, 1))
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.constant_(self.gate[-1].bias, -1.7)

    def forward(self, base, heads, memory, positions, class_weight, bias, scale):
        tokens = memory.flatten(1, 2).float()
        coords = positions.flatten(1, 2)
        if self.adapted:
            tokens = tokens + 0.4 * self.delta(tokens)
        local = (linear(tokens, class_weight, bias) / 1.5).softmax(-1)
        base_top, base_class = base.topk(2, 1)
        token_top, token_class = local.topk(2, 2)
        token_entropy = -(local * local.clamp_min(1e-12).log()).sum(2)
        aligned = (token_class[..., 0] == base_class[:, :1]).float()
        step = tokens.new_tensor([0.0, .3333, .6667, 1.0]).repeat_interleave(4).expand(len(base), -1)
        token_features = torch.stack((token_top[..., 0], token_top[..., 0] - token_top[..., 1],
                                     token_entropy, coords[..., 0], coords[..., 1], step), 2)
        weights = self.token(token_features).softmax(1)
        belief = (weights * local).sum(1)
        sparsity = torch.stack((base_top[:, 0], base_top[:, 0] - base_top[:, 1],
                                -(base * base.clamp_min(1e-12).log()).sum(1),
                                aligned.mean(1), token_top[..., 0].mean(1)), 1)
        latest = heads.argmax(2)
        agrees = (latest == base_class[:, :1]).float()
        fraction = 0.45 * scale * self.gate(torch.cat((sparsity, agrees), 1)).sigmoid()
        merged = (1 - fraction) * base + fraction * belief
        return merged.clamp_min(1e-12).log()


def prepack(values, single, device):
    base = []
    with torch.no_grad():
        for section in values["heads"].split(256):
            base.append(decide(section.to(device), single).cpu())
    return (torch.cat(base), *(values[field] for field in FIELDS))


def get_metrics(model, bank, labels, weight, bias, device, strength):
    chosen = []
    with torch.inference_mode():
        for start in range(0, len(labels), 128):
            values = [entry[start:start + 128].to(device) for entry in bank]
            chosen.append(model(*values, weight, bias, strength).topk(5, 1).indices.cpu().numpy())
    return score(np.concatenate(chosen), labels)


def fit(args, ids, labels, masks, single, teacher, configs, weight, bias, device, provenance):
    fname = args.out / "embedding-frozen.pt"
    if fname.exists():
        raise FileExistsError("The embedding experiment is already frozen")
    original, validation, cal_y = train_sources(args, ids, labels, masks, args.caches, configs, teacher)
    extra, external = read_extra(args.extra, provenance["teacher_sha256"])
    bank = [prepack(source[0], single, device) for source in (original, extra)]
    train = tuple(torch.cat(field) for field in zip(*bank))
    train_y = torch.cat((original[1], extra[1]))
    target = torch.cat((original[2], extra[2]))
    calibration = prepack(validation, single, device)
    history, variants = {}, {}
    for adapted in (False, True):
        torch.manual_seed(3183)
        model = EmbeddingMemory(adapted).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.025)
        candidates = []
        for epoch in range(1, 9):
            model.train()
            for batch in torch.randperm(len(train_y)).split(96):
                data = tuple(part[batch].to(device) for part in train)
                predicted = model(*data, weight, bias, 1.0)
                baseline_log = data[0].clamp_min(1e-12).log()
                loss = objective(predicted, target[batch].to(device), train_y[batch].to(device), baseline_log, "weighted")
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            if epoch not in (1, 3, 5, 8):
                continue
            model.eval()
            for strength in (0.50, 0.75, 1.0, 1.25):
                result = get_metrics(model, calibration, cal_y, weight, bias, device, strength)
                candidates.append({"adapted": adapted, "epoch": epoch, "strength": strength,
                                   "calibration": result, "state": serialize(model)})
                print("EMBEDDING", adapted, epoch, strength, result["hits1"], result["hits5"], flush=True)
        name = "feature_adapter" if adapted else "fixed_tokens"
        history[name] = [{key: val for key, val in item.items() if key != "state"} for item in candidates]
        variants[name] = max(candidates, key=lambda item: (item["calibration"]["hits1"], -item["strength"]))
    torch.save({"provenance": provenance, "variants": variants}, fname)
    write_json(args.out / "embedding-fit.json", {"provenance": provenance, "extra_split": external, "trials": history,
                                                 "winners": {name: {k: v for k, v in item.items() if k != "state"}
                                                             for name, item in variants.items()}})


def evaluate(args, rows, ids, labels, masks, single, weight, bias, device, provenance):
    snapshot_file = args.out / "embedding-frozen.pt"
    snapshot = torch.load(snapshot_file, weights_only=True, map_location="cpu")
    if snapshot["provenance"] != provenance:
        raise ValueError("Scored inputs differ from the frozen embedding fit")
    result = load_comparisons(args.comparisons, rows)
    models = {}
    for name, record in snapshot["variants"].items():
        module = EmbeddingMemory(record["adapted"]).to(device).eval()
        module.load_state_dict({key: torch.tensor(val) for key, val in record["state"].items()}, strict=True)
        models[name] = (module, record["strength"])
        result[name] = np.empty((len(rows), 5), dtype=np.int16)
    with torch.inference_mode():
        for section, fields in trace_sections(args.trace, ids, FIELDS):
            for start in range(0, len(fields["heads"]), 128):
                values = [fields[key][start:start + 128].to(device) for key in FIELDS]
                base = decide(values[0], single)
                for name, (module, strength) in models.items():
                    ranks = module(base, *values, weight, bias, strength).topk(5, 1).indices.cpu().numpy()
                    first = section.start + start
                    result[name][first:first + len(ranks)] = ranks
            print(f"EMBEDDING_EVAL {section.stop}/{len(rows)}", flush=True)
    budgets = {name: {"full_forwards": 4 if name == "teacher" else 1, "local_observations": 16 if name == "teacher" else 4}
               for name in result}
    dump_results(args, rows, labels, masks, result, budgets, {**provenance, "snapshot_sha256": sha256(snapshot_file)})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("fit", "evaluate"), required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--caches", type=Path, nargs=4, required=True)
    parser.add_argument("--extra", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--single", type=Path, required=True)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--comparisons", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    torch.set_num_threads(4)
    index = args.data / "validation-index.jsonl"
    seen = args.data / "full_seen.txt"
    rows = load_index(index)
    labels = np.asarray([row["class_index"] for row in rows], dtype=np.int64)
    ids = np.asarray([row["validation_id"] for row in rows], dtype=np.int32)
    masks = split_masks(rows, seen)
    single, teacher = current_plan(read_json(args.single)), previous_scheme(args.teacher)
    trace = read_json(args.trace / "config.json")
    configs = [validate_cache(path, index, bool(i % 2), len(rows)) for i, path in enumerate(args.caches)]
    if trace["index_sha256"] != sha256(index) or trace["checkpoint_sha256"] != sha256(args.checkpoint):
        raise ValueError("Embedding trace provenance is inconsistent")
    provenance = {"trace": trace, "caches": configs, "seen_sha256": sha256(seen), "teacher_sha256": sha256(args.teacher),
                  "single_sha256": sha256(args.single), "comparisons_sha256": sha256(args.comparisons),
                  "code_sha256": sha256(Path(__file__)), "extra_sha256": sha256(args.extra / "training-config.json"),
                  "training_helpers_sha256": sha256(Path(__file__).with_name("train_architecture_targeted.py"))}
    device = torch.device(args.device)
    checkpoint = torch.load(args.checkpoint, weights_only=True, map_location="cpu")["model"]
    weight, bias = (checkpoint[f"focus_net.head.{key}"].float().to(device) for key in ("weight", "bias"))
    del checkpoint
    args.out.mkdir(parents=True, exist_ok=True)
    if args.phase == "fit":
        fit(args, ids, labels, masks, single, teacher, configs, weight, bias, device, provenance)
    else:
        evaluate(args, rows, ids, labels, masks, single, weight, bias, device, provenance)


if __name__ == "__main__":
    main()
