import argparse
from pathlib import Path
import warnings

import numpy as np
import torch
from torch import nn
from torch.nn.functional import cosine_similarity, layer_norm

from collect_architecture_trace import initialize
from distill_architecture_readout import dump_results, load_comparisons, serialize
from evaluate_adaptive_readouts import read_json, score, split_masks, write_json
from evaluate_full_second96 import load_index
from evaluate_learned_scale import sha256
from evaluate_view_fusion import current_plan, decide


def trace_sections(path, ids, keys):
    config = read_json(path / "config.json")
    width = config["width"]
    if read_json(path / "complete.json")["n"] != len(ids) or config["n"] != len(ids):
        raise ValueError("The observation trace is incomplete")
    for start in range(0, len(ids), width):
        section = slice(start, min(start + width, len(ids)))
        with np.load(path / f"trace-{start // width:03d}.npz", allow_pickle=False) as data:
            np.testing.assert_array_equal(data["ids"], ids[section])
            yield section, {key: torch.from_numpy(data[key]) for key in keys}


class Gate(nn.Module):
    def __init__(self, mode, features=384):
        super().__init__()
        self.mode = mode
        if mode == "scalar":
            self.strength = nn.Parameter(torch.zeros(()))
        else:
            width = 5
            if mode == "feature":
                self.reduce = nn.Linear(features, 16, bias=False)
                width += 32
            self.estimate = nn.Sequential(nn.Linear(width, 24), nn.SiLU(), nn.Linear(24, 1))
            nn.init.zeros_(self.estimate[-1].weight)
            nn.init.zeros_(self.estimate[-1].bias)

    def forward(self, state, delta, scale=0.6):
        with torch.autocast(device_type=state.device.type, enabled=False):
            if self.mode == "scalar":
                change = self.strength
            else:
                before, incoming = state.float(), delta.float()
                side = int(before.shape[1] ** 0.5)
                axis = torch.linspace(-1, 1, side, device=state.device)
                xy = torch.stack(torch.meshgrid(axis, axis, indexing="ij"), dim=-1).reshape(1, -1, 2)
                stats = torch.stack((before.square().mean(-1).sqrt().log1p(),
                                     incoming.square().mean(-1).sqrt().log1p(),
                                     cosine_similarity(before, incoming, dim=-1)), dim=-1)
                features = [stats, xy.expand(len(state), -1, -1)]
                if self.mode == "feature":
                    features.extend([self.reduce(layer_norm(value, (value.shape[-1],))) for value in (before, incoming)])
                change = self.estimate(torch.cat(features, dim=-1))
            gain = (1 + scale * change.tanh()).to(delta.dtype)
            return delta * gain + state


def last_scores(model, state):
    with torch.autocast(device_type=state.device.type, enabled=state.is_cuda):
        logits = model.policy_net_classifier_list[3](state)
        logits = model.policy_net_norm[4](logits)
        logits = model.policy_net_avgpool(logits.transpose(1, 2)).flatten(1)
        return model.policy_net_head[4](model.policy_net_pre_logits(logits)).float()


def readout(model, gate, before, delta, heads, single, scale):
    final_state = gate(before, delta, scale) if gate is not None else delta + before
    last = last_scores(model, final_state)
    changed = torch.cat((heads[:, :4], last[:, None], heads[:, 5:]), dim=1)
    return decide(changed, single), last


def development(args, ids, masks):
    use = masks["previously_used"]
    keys = ("before", "delta", "heads")
    parts = []
    for section, bank in trace_sections(args.trace, ids, keys):
        take = use[section]
        parts.append(tuple(bank[key][take] for key in keys))
    return tuple(torch.cat(field) for field in zip(*parts))


def verify_identity(model, data, single):
    before, delta, heads = data
    with torch.inference_mode():
        _, last = readout(model, None, before, delta, heads, single, 0)
    torch.testing.assert_close(last, heads[:, 4], atol=0, rtol=0)


def make_predictions(model, gate, tensors, single, device, scale):
    result = []
    with torch.inference_mode():
        for start in range(0, len(tensors[0]), 64):
            batch = tuple(value[start:start + 64].to(device) for value in tensors)
            prediction, _ = readout(model, gate, *batch, single, scale)
            result.append(prediction.topk(5, 1).indices.cpu().numpy())
    return np.concatenate(result)


def train(args, model, device, ids, labels, masks, single, provenance):
    path = args.out / "gate-frozen.pt"
    if path.exists():
        raise FileExistsError("The writeback parameters are already frozen")
    traces = development(args, ids, masks)
    train_mask = masks["fit"][masks["previously_used"]]
    cal_mask = masks["calibration"][masks["previously_used"]]
    training = tuple(value[train_mask] for value in traces)
    calibration = tuple(value[cal_mask] for value in traces)
    truth = torch.from_numpy(labels[masks["fit"]])
    answers = labels[masks["calibration"]]
    verify_identity(model, tuple(value[:64].to(device) for value in training), single)
    trials, frozen = {}, {}
    for mode in ("scalar", "stats", "feature"):
        torch.manual_seed(1150)
        gate = Gate(mode).to(device)
        optimizer = torch.optim.AdamW(gate.parameters(), lr=0.001, weight_decay=0.02)
        candidates = []
        for epoch in range(1, 7):
            gate.train()
            for batch in torch.randperm(len(truth)).split(64):
                tensors = [source[batch].to(device) for source in training]
                labels_on_device = truth[batch].to(device)
                optimizer.zero_grad()
                values, _ = readout(model, gate, *tensors, single, 0.6)
                loss = -values.gather(1, labels_on_device[:, None]).clamp_min(1e-12).log().mean()
                loss.backward()
                optimizer.step()
            if epoch not in (1, 3, 6):
                continue
            gate.eval()
            for scale in (0.2, 0.4, 0.6):
                prediction = make_predictions(model, gate, calibration, single, device, scale)
                report = score(prediction, answers)
                candidates.append({"mode": mode, "epoch": epoch, "scale": scale,
                                   "calibration": report, "state": serialize(gate)})
                print("GATE", mode, epoch, scale, report["hits1"], report["hits5"], flush=True)
        trials[mode] = [{k: v for k, v in trial.items() if k != "state"} for trial in candidates]
        frozen[mode] = max(candidates, key=lambda trial: trial["calibration"]["hits1"])
    variants = {"constant": frozen["scalar"], "gated": max((frozen["stats"], frozen["feature"]),
                key=lambda trial: trial["calibration"]["hits1"])}
    torch.save({"provenance": provenance, "variants": variants}, path)
    write_json(args.out / "gate-fit.json", {"provenance": provenance, "trials": trials,
                                          "winners": {name: {k: v for k, v in plan.items() if k != "state"}
                                                      for name, plan in variants.items()}})


def restore(plan, device):
    gate = Gate(plan["mode"]).to(device).eval()
    gate.load_state_dict({name: torch.tensor(value) for name, value in plan["state"].items()}, strict=True)
    return gate


def evaluate(args, models, rows, ids, labels, masks, single, provenance):
    snapshot_file = args.out / "gate-frozen.pt"
    checkpoint = torch.load(snapshot_file, map_location="cpu", weights_only=True)
    if checkpoint["provenance"] != provenance:
        raise ValueError("The gate experiment differs from the frozen parameters")
    assignments = {}
    ranks = load_comparisons(args.comparisons, rows)
    for i, (name, plan) in enumerate(checkpoint["variants"].items()):
        model, device = models[i % len(models)]
        assignments[name] = (model, device, restore(plan, device), plan["scale"])
        ranks[name] = np.empty((len(rows), 5), dtype=np.int16)
    keys = ("before", "delta", "heads")
    for section, bank in trace_sections(args.trace, ids, keys):
        tensors = tuple(bank[key] for key in keys)
        for name, (model, device, gate, scale) in assignments.items():
            ranks[name][section] = make_predictions(model, gate, tensors, single, device, scale)
        if section.start % (1024 * 12) == 0:
            model, device = models[0]
            verify_identity(model, tuple(value[:64].to(device) for value in tensors), single)
        print(f"GATE_EVAL {section.stop}/{len(rows)}", flush=True)
    budgets = {name: {"full_forwards": 4 if name == "teacher" else 1, "local_observations": 16 if name == "teacher" else 4}
               for name in ranks}
    dump_results(args, rows, labels, masks, ranks, budgets, {**provenance, "snapshot_sha256": sha256(snapshot_file)})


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
    parser.add_argument("--devices", type=int, default=1)
    args = parser.parse_args()
    if not 1 <= args.devices <= torch.cuda.device_count():
        parser.error("Requested devices are not CUDA-visible")
    warnings.filterwarnings("ignore", category=FutureWarning)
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
        raise ValueError("State replay uses a different checkpoint or data index")
    provenance = {"trace": config, "single_sha256": sha256(args.single), "seen_sha256": sha256(seen),
                  "code_sha256": sha256(Path(__file__)), "comparisons_sha256": sha256(args.comparisons)}
    args.out.mkdir(parents=True, exist_ok=True)
    devices = [torch.device(f"cuda:{i}") for i in range(args.devices)]
    models = [(initialize(args.checkpoint, device), device) for device in devices]
    if args.phase == "fit":
        train(args, *models[0], ids, labels, masks, single, provenance)
    else:
        evaluate(args, models, rows, ids, labels, masks, single, provenance)


if __name__ == "__main__":
    main()
