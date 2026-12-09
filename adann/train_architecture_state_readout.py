import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn.functional import linear

from distill_architecture_readout import dump_results, load_comparisons, serialize, student_input
from evaluate_adaptive_readouts import read_json, score, split_masks, write_json
from evaluate_full_second96 import load_index
from evaluate_learned_scale import sha256
from evaluate_tight_views import previous_scheme
from evaluate_view_fusion import current_plan, decide, validate_cache
from train_architecture_gate import trace_sections
from train_architecture_targeted import objective, read_extra, train_sources


def token_sections(path, ids):
    config = read_json(path / "config.json")
    if config["n"] != len(ids) or read_json(path / "complete.json")["n"] != len(ids):
        raise ValueError("Final token collection is incomplete")
    for start in range(0, len(ids), config["width"]):
        span = slice(start, min(start + config["width"], len(ids)))
        with np.load(path / f"tokens-{start // config['width']:03d}.npz", allow_pickle=False) as raw:
            np.testing.assert_array_equal(raw["ids"], ids[span])
            yield span, torch.from_numpy(raw["tokens"])


class StateReadout(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        if mode in ("attention", "attention_bias"):
            self.key = nn.Linear(384, 32, bias=False)
            self.query = nn.Linear(384, 32, bias=False)
            self.position = nn.Linear(2, 32, bias=False)
            nn.init.zeros_(self.query.weight)
        if mode != "bias":
            self.adapter = nn.Sequential(nn.Linear(384, 32, bias=False), nn.GELU(), nn.Linear(32, 384, bias=False))
            nn.init.zeros_(self.adapter[-1].weight)
        if mode in ("bias", "attention_bias"):
            self.bias = nn.Parameter(torch.zeros(1000))

    def forward(self, heads, tokens, weight, single, strength):
        base = decide(heads, single).clamp_min(1e-12).log()
        if self.mode == "bias":
            return base + strength * self.bias.tanh()
        vectors = tokens.float()
        equally_weighted = vectors.mean(1)
        if self.mode.startswith("attention"):
            side = int(vectors.shape[1] ** 0.5)
            axis = vectors.new_tensor(np.linspace(-1, 1, side))
            positions = torch.stack(torch.meshgrid(axis, axis, indexing="ij"), -1).reshape(-1, 2)
            query = self.query(equally_weighted)
            keys = self.key(vectors) + self.position(positions)
            attention = ((keys * query[:, None]).sum(-1) * (32 ** -0.5)).softmax(1)
            summary = (attention[..., None] * vectors).sum(1)
        else:
            summary = equally_weighted
        patch = summary - equally_weighted + 0.3 * self.adapter(summary)
        modification = linear(patch, weight)
        adjusted = torch.cat((heads[:, :4], heads[:, 4:5] + strength * modification[:, None], heads[:, 5:]), 1)
        values = decide(adjusted, single).clamp_min(1e-12).log()
        if self.mode == "attention_bias":
            values = values + strength * self.bias.tanh()
        return values


def paired_banks(args, ids, labels, masks, configs, single, teacher, provenance):
    original, validation, cal_y = train_sources(args, ids, labels, masks, args.caches, configs, teacher)
    additional, extra_split = read_extra(args.extra, provenance["teacher_sha256"])
    v2 = read_json(args.extra / "training-index.json")
    positions = [[] for _ in range(1000)]
    for i, record in enumerate(v2):
        positions[record["class_index"]].append(i)
    fit_ids = sorted(i for group in positions for i in sorted(group, key=lambda row: v2[row]["sha256"])[:-2])
    partial = torch.cat([tokens for _, tokens in token_sections(args.tokens / "extra", np.arange(len(v2)))])[fit_ids]
    truth = torch.cat((original[1], additional[1]))
    guidance = torch.cat((original[2], additional[2]))
    original_fit, original_cal = [], []
    for span, tokens in token_sections(args.tokens / "validation", ids):
        original_fit.append(tokens[masks["fit"][span]])
        original_cal.append(tokens[masks["calibration"][span]])
    all_tokens = torch.cat((*original_fit, partial))
    heads = torch.cat((original[0]["heads"], additional[0]["heads"]))
    return (heads, all_tokens, truth, guidance), (validation["heads"], torch.cat(original_cal), cal_y), extra_split


def check(model, calibration, weight, single, device, scale):
    heads, tokens, truth = calibration
    results = []
    with torch.inference_mode():
        for start in range(0, len(truth), 128):
            h, x = heads[start:start + 128].to(device), tokens[start:start + 128].to(device)
            results.append(model(h, x, weight, single, scale).topk(5, 1).indices.cpu().numpy())
    return score(np.concatenate(results), truth)


def train(args, ids, labels, masks, configs, single, teacher, weight, device, provenance):
    out = args.out / "state-frozen.pt"
    if out.exists():
        raise FileExistsError("The final-state models are already frozen")
    training, calibration, external = paired_banks(args, ids, labels, masks, configs, single, teacher, provenance)
    heads, tokens, labels, guide = training
    choices, history = {}, {}
    for mode in ("bias", "adapter", "attention", "attention_bias"):
        torch.manual_seed(827)
        model = StateReadout(mode).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.0008, weight_decay=0.02)
        candidates = []
        for epoch in range(1, 10):
            model.train()
            for samples in torch.randperm(len(labels)).split(96):
                logs, state = heads[samples].to(device), tokens[samples].to(device)
                current = model(logs, state, weight, single, 1.0)
                with torch.no_grad():
                    old = decide(logs, single).clamp_min(1e-12).log()
                desired = guide[samples].to(device)
                actual = labels[samples].to(device)
                task = objective(current, desired, actual, old, "weighted")
                anchor = ((current.log_softmax(1) - old.log_softmax(1)) ** 2).mean()
                optimizer.zero_grad()
                (task + 0.012 * anchor).backward()
                optimizer.step()
            if epoch not in (1, 3, 6, 9):
                continue
            model.eval()
            for scale in (.25, .5, .75, 1.0, 1.3):
                result = check(model, calibration, weight, single, device, scale)
                candidates.append({"mode": mode, "epoch": epoch, "scale": scale, "calibration": result,
                                   "state": serialize(model)})
                print("STATE", mode, epoch, scale, result["hits1"], result["hits5"], flush=True)
        history[mode] = [{k: v for k, v in record.items() if k != "state"} for record in candidates]
        choices[mode] = max(candidates, key=lambda record: (record["calibration"]["hits1"], -record["scale"]))
    locked = {"bias": choices["bias"], "state_adapter": max((plan for key, plan in choices.items() if key != "bias"),
                                                          key=lambda plan: plan["calibration"]["hits1"])}
    torch.save({"provenance": provenance, "selected": locked}, out)
    write_json(args.out / "state-fit.json", {"provenance": provenance, "extra_split": external, "trials": history,
                                            "winners": {key: {k: v for k, v in row.items() if k != "state"}
                                                        for key, row in locked.items()}})


def evaluate(args, rows, ids, labels, masks, single, weight, device, provenance):
    file = args.out / "state-frozen.pt"
    selected = torch.load(file, map_location="cpu", weights_only=True)
    if selected["provenance"] != provenance:
        raise ValueError("The state experiment uses changed inputs")
    predictions = load_comparisons(args.comparisons, rows)
    variants = {}
    for name, design in selected["selected"].items():
        module = StateReadout(design["mode"]).eval().to(device)
        module.load_state_dict({key: torch.tensor(value) for key, value in design["state"].items()}, strict=True)
        predictions[name] = np.empty((len(rows), 5), dtype=np.int16)
        variants[name] = (module, design["scale"])
    traces = trace_sections(args.trace, ids, ("heads",))
    state = token_sections(args.tokens / "validation", ids)
    with torch.inference_mode():
        for (section, batch), (region, tokens) in zip(traces, state, strict=True):
            if section != region:
                raise ValueError("State tokens do not align with readouts")
            for index in range(0, len(tokens), 128):
                h = batch["heads"][index:index + 128].to(device)
                z = tokens[index:index + 128].to(device)
                for name, (model, scale) in variants.items():
                    rank = model(h, z, weight, single, scale).topk(5, 1).indices.cpu().numpy()
                    start = section.start + index
                    predictions[name][start:start + len(rank)] = rank
            print(f"STATE_EVAL {section.stop}/{len(ids)}", flush=True)
    budget = {name: {"full_forwards": 4 if name == "teacher" else 1, "local_observations": 16 if name == "teacher" else 4}
              for name in predictions}
    dump_results(args, rows, labels, masks, predictions, budget, {**provenance, "snapshot_sha256": sha256(file)})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("fit", "evaluate"), required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--tokens", type=Path, required=True)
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
    traces = read_json(args.trace / "config.json")
    configs = [validate_cache(path, index, bool(i % 2), len(rows)) for i, path in enumerate(args.caches)]
    val_tokens = read_json(args.tokens / "validation" / "config.json")
    extra_tokens = read_json(args.tokens / "extra" / "config.json")
    if val_tokens["index_sha256"] != sha256(index) or val_tokens["checkpoint_sha256"] != sha256(args.checkpoint):
        raise ValueError("The final state bank does not match the referenced data or model")
    if extra_tokens["index_sha256"] != sha256(args.extra / "training-index.json"):
        raise ValueError("Supplemental states do not align with teacher scores")
    provenance = {"trace": traces, "validation_tokens": val_tokens, "extra_tokens": extra_tokens,
                  "caches": configs, "seen_sha256": sha256(seen), "teacher_sha256": sha256(args.teacher),
                  "single_sha256": sha256(args.single), "comparisons_sha256": sha256(args.comparisons),
                  "code_sha256": sha256(Path(__file__)), "extra_sha256": sha256(args.extra / "training-config.json")}
    device = torch.device(args.device)
    checkpoint = torch.load(args.checkpoint, weights_only=True, map_location="cpu")["model"]
    weight = checkpoint["policy_net_head.4.weight"].float().to(device)
    del checkpoint
    args.out.mkdir(parents=True, exist_ok=True)
    if args.phase == "fit":
        train(args, ids, labels, masks, configs, single, teacher, weight, device, provenance)
    else:
        evaluate(args, rows, ids, labels, masks, single, weight, device, provenance)


if __name__ == "__main__":
    main()
