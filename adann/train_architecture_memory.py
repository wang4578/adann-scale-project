import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn.functional import cross_entropy, linear

from distill_architecture_readout import dump_results, load_comparisons, serialize, student_input
from evaluate_adaptive_readouts import read_json, score, split_masks, write_json
from evaluate_full_second96 import load_index
from evaluate_learned_scale import sha256
from evaluate_view_fusion import current_plan
from train_architecture_gate import trace_sections


MODES = ("pooled", "no_position", "spatial")
FIELDS = ("heads", "memory", "positions")


def readout_inputs(heads, memory, positions, single, weight, bias, mode):
    base, shortlist, features = student_input(heads, single)
    tokens = memory.flatten(1, 2).float()
    coords = positions.flatten(1, 2)
    steps = heads.new_tensor((0, 1, 2, 3)).repeat_interleave(4) / 3
    if mode == "pooled":
        tokens = tokens.mean(1, keepdim=True).expand_as(tokens)
        steps = steps * 0
    if mode != "spatial":
        coords = coords * 0
    log_prob = (linear(tokens, weight, bias) / 1.25).log_softmax(-1)
    maxima = log_prob.topk(2, dim=2).values
    index = shortlist[:, None].expand(-1, log_prob.shape[1], -1)
    evidence = log_prob.gather(2, index).transpose(1, 2)
    shape = (len(heads), shortlist.shape[1], log_prob.shape[1])
    local_peak = maxima[:, None, :, 0].expand(shape)
    local_gap = (maxima[:, None, :, 0] - maxima[:, None, :, 1]).expand(shape)
    token_xy = coords[:, None].expand(*shape, 2)
    token_step = steps[None, None, :].expand(shape)
    observed = torch.stack((evidence, evidence - local_peak, local_peak, local_gap, token_step,
                            token_xy[..., 0], token_xy[..., 1]), -1).clamp(-12, 12)
    return base, shortlist, features, observed


class MemoryClassifier(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.query = nn.Linear(width, 24)
        self.key = nn.Linear(7, 24)
        self.value = nn.Sequential(nn.Linear(7, 24), nn.SiLU())
        self.output = nn.Sequential(nn.Linear(48, 24), nn.SiLU(), nn.Linear(24, 1))
        nn.init.zeros_(self.output[-1].weight)
        nn.init.zeros_(self.output[-1].bias)

    def forward(self, base, shortlist, semantic, observed, strength):
        query = self.query(semantic)
        keys = self.key(observed)
        attention = ((keys * query[:, :, None]).sum(-1) / (keys.shape[-1] ** 0.5)).softmax(2)
        values = self.value(observed)
        memory = (attention[..., None] * values).sum(2)
        correction = 0.8 * strength * self.output(torch.cat((query, memory), -1)).squeeze(-1).tanh()
        return base.scatter(1, shortlist, base.gather(1, shortlist) + correction)


def prepare(data, mask, single, parameters, device, mode):
    result = []
    filtered = tuple(value[mask] for value in data)
    with torch.inference_mode():
        for start in range(0, len(filtered[0]), 128):
            inputs = tuple(value[start:start + 128].to(device) for value in filtered)
            packaged = readout_inputs(*inputs, single, *parameters, mode)
            result.append(tuple(value.cpu() for value in packaged))
    return tuple(torch.cat(field).clone() for field in zip(*result))


def train_detector(model, train, truth, validation, answers, device, mode):
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.03)
    records = []
    for epoch in range(1, 9):
        model.train()
        for selected in torch.randperm(len(truth)).split(96):
            entries = tuple(arr[selected].to(device) for arr in train)
            optimizer.zero_grad()
            loss = cross_entropy(model(*entries, 1.0), truth[selected].to(device))
            loss.backward()
            optimizer.step()
        if epoch not in (2, 4, 8):
            continue
        model.eval()
        with torch.inference_mode():
            for strength in (0.25, 0.5, 0.75, 1.0):
                chosen = []
                for start in range(0, len(validation[0]), 128):
                    entries = tuple(value[start:start + 128].to(device) for value in validation)
                    chosen.append(model(*entries, strength).topk(5, 1).indices.cpu().numpy())
                metrics = score(np.concatenate(chosen), answers)
                records.append({"mode": mode, "epoch": epoch, "strength": strength, "calibration": metrics,
                                "width": train[2].shape[-1], "weights": serialize(model)})
                print("MEMORY", mode, epoch, strength, metrics["hits1"], metrics["hits5"], flush=True)
    return records


def train(args, ids, labels, masks, single, parameters, device, provenance):
    target = args.out / "memory-frozen.pt"
    if target.exists():
        raise FileExistsError("The independent memory is already frozen")
    used = masks["previously_used"]
    base = []
    for section, fields in trace_sections(args.trace, ids, FIELDS):
        base.append(tuple(fields[key][used[section]] for key in FIELDS))
    data = tuple(torch.cat(field) for field in zip(*base))
    train_mask = masks["fit"][used]
    cal_mask = masks["calibration"][used]
    truth = torch.from_numpy(labels[masks["fit"]])
    answers = labels[masks["calibration"]]
    selected, history = {}, {}
    for mode in MODES:
        torch.manual_seed(332)
        training = prepare(data, train_mask, single, parameters, device, mode)
        calibration = prepare(data, cal_mask, single, parameters, device, mode)
        model = MemoryClassifier(training[2].shape[-1]).to(device)
        records = train_detector(model, training, truth, calibration, answers, device, mode)
        selected[mode] = max(records, key=lambda plan: (plan["calibration"]["hits1"], -plan["strength"]))
        history[mode] = [{k: v for k, v in entry.items() if k != "weights"} for entry in records]
    torch.save({"provenance": provenance, "plans": selected}, target)
    write_json(args.out / "memory-fit.json", {"provenance": provenance, "trials": history,
                                             "winners": {mode: {k: v for k, v in plan.items() if k != "weights"}
                                                         for mode, plan in selected.items()}})


def open_model(plan, device):
    model = MemoryClassifier(plan["width"]).to(device).eval()
    model.load_state_dict({name: torch.tensor(value) for name, value in plan["weights"].items()}, strict=True)
    return model


def evaluate(args, rows, ids, labels, masks, single, parameters, device, provenance):
    source = args.out / "memory-frozen.pt"
    snapshot = torch.load(source, map_location="cpu", weights_only=True)
    if snapshot["provenance"] != provenance:
        raise ValueError("Evaluation data differ from the locked memory models")
    predictions = load_comparisons(args.comparisons, rows)
    learned = {}
    for mode, plan in snapshot["plans"].items():
        learned[mode] = (open_model(plan, device), plan["strength"])
        predictions[mode] = np.empty((len(ids), 5), dtype=np.int16)
    with torch.inference_mode():
        for section, fields in trace_sections(args.trace, ids, FIELDS):
            length = len(fields["heads"])
            for offset in range(0, length, 128):
                batch = tuple(fields[key][offset:offset + 128].to(device) for key in FIELDS)
                base = section.start + offset
                for mode, (model, scale) in learned.items():
                    packed = readout_inputs(*batch, single, *parameters, mode)
                    ranks = model(*packed, scale).topk(5, dim=1).indices.cpu().numpy()
                    predictions[mode][base:base + len(ranks)] = ranks
            print(f"MEMORY_EVAL {section.stop}/{len(ids)}", flush=True)
    budget = {name: {"local_observations": 16 if name == "teacher" else 4, "full_forwards": 4 if name == "teacher" else 1}
              for name in predictions}
    dump_results(args, rows, labels, masks, predictions, budget, {**provenance, "snapshot_sha256": sha256(source)})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("fit", "evaluate"), required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--single", type=Path, required=True)
    parser.add_argument("--comparisons", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    torch.set_num_threads(4)
    index = args.data / "validation-index.jsonl"
    seen = args.data / "full_seen.txt"
    rows = load_index(index)
    ids = np.asarray([row["validation_id"] for row in rows], dtype=np.int32)
    labels = np.asarray([row["class_index"] for row in rows], dtype=np.int64)
    masks = split_masks(rows, seen)
    single = current_plan(read_json(args.single))
    config = read_json(args.trace / "config.json")
    if config["index_sha256"] != sha256(index) or config["checkpoint_sha256"] != sha256(args.checkpoint):
        raise ValueError("The trace uses a different model or image order")
    provenance = {"trace": config, "single_sha256": sha256(args.single), "seen_sha256": sha256(seen),
                  "code_sha256": sha256(Path(__file__)), "comparisons_sha256": sha256(args.comparisons)}
    device = torch.device(args.device)
    checkpoint = torch.load(args.checkpoint, weights_only=True, map_location="cpu")["model"]
    parameters = tuple(checkpoint[f"focus_net.head.{key}"].float().to(device) for key in ("weight", "bias"))
    del checkpoint
    args.out.mkdir(parents=True, exist_ok=True)
    if args.phase == "fit":
        train(args, ids, labels, masks, single, parameters, device, provenance)
    else:
        evaluate(args, rows, ids, labels, masks, single, parameters, device, provenance)


if __name__ == "__main__":
    main()
