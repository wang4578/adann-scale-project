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
from train_architecture_state_readout import token_sections
from train_architecture_targeted import objective, read_extra, train_sources


def spatial_sections(path, ids):
    config = read_json(path / "config.json")
    done = read_json(path / "complete.json")
    if config["n"] != len(ids) or done["n"] != len(ids) or not done["global_logits_match_native"]:
        raise ValueError("The original full-frame spatial trace is incomplete")
    for start in range(0, len(ids), config["width"]):
        section = slice(start, min(start + config["width"], len(ids)))
        with np.load(path / f"spatial-{start // config['width']:03d}.npz", allow_pickle=False) as raw:
            np.testing.assert_array_equal(raw["ids"], ids[section])
            yield section, torch.from_numpy(raw["vectors"])


class CrossReadout(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.key = nn.Linear(384, 32, bias=False)
        self.query = nn.Linear(384 if mode == "global_query" else 768, 32, bias=False)
        self.pos = nn.Linear(2, 32, bias=False)
        nn.init.zeros_(self.query.weight)
        if mode == "cross_adapt":
            self.adapter = nn.Sequential(nn.Linear(384, 24, bias=False), nn.GELU(), nn.Linear(24, 384, bias=False))
            nn.init.zeros_(self.adapter[-1].weight)

    def forward(self, heads, state, spatial, weight, single, gain):
        vectors = spatial.float()
        global_mean = vectors.mean(1)
        source = global_mean if self.mode == "global_query" else torch.cat((state.float().mean(1), global_mean), 1)
        dim = int(vectors.shape[1] ** 0.5)
        axis = torch.linspace(-1, 1, dim, device=vectors.device)
        locations = torch.stack(torch.meshgrid(axis, axis, indexing="ij"), -1).reshape(-1, 2)
        query = self.query(source)
        keys = self.key(vectors) + self.pos(locations)
        attention = ((keys * query[:, None]).sum(-1) / (keys.shape[-1] ** 0.5)).softmax(1)
        new_summary = (vectors * attention[:, :, None]).sum(1)
        jump = new_summary - global_mean
        if self.mode == "cross_adapt":
            jump = jump + 0.3 * self.adapter(new_summary)
        changed = heads[:, 5] + gain * linear(jump, weight)
        scores = torch.cat((heads[:, :5], changed[:, None]), 1)
        return decide(scores, single).clamp_min(1e-12).log()


def grab_shards(args, kind, ids):
    local = token_sections(args.tokens / kind, ids)
    whole = spatial_sections(args.spatial / kind, ids)
    for (section, state), (same, spatial) in zip(local, whole, strict=True):
        if section != same:
            raise ValueError("Spatial trace and token bank have different shard boundaries")
        yield section, state, spatial


def banks(args, ids, labels, masks, configs, teacher, provenance):
    original, cal, cal_y = train_sources(args, ids, labels, masks, args.caches, configs, teacher)
    extra, external = read_extra(args.extra, provenance["teacher_sha256"])
    v2_index = read_json(args.extra / "training-index.json")
    by_class = [[] for _ in range(1000)]
    for i, row in enumerate(v2_index):
        by_class[row["class_index"]].append(i)
    extra_fit = sorted(i for group in by_class for i in sorted(group, key=lambda i: v2_index[i]["sha256"])[:-2])
    train_state, train_map, val_state, val_map = [], [], [], []
    for span, state, spatial in grab_shards(args, "validation", ids):
        train_state.append(state[masks["fit"][span]])
        train_map.append(spatial[masks["fit"][span]])
        val_state.append(state[masks["calibration"][span]])
        val_map.append(spatial[masks["calibration"][span]])
    v2 = list(grab_shards(args, "extra", np.arange(len(v2_index))))
    train = (torch.cat((original[0]["heads"], extra[0]["heads"])),
             torch.cat((*train_state, torch.cat([row[1] for row in v2])[extra_fit])),
             torch.cat((*train_map, torch.cat([row[2] for row in v2])[extra_fit])),
             torch.cat((original[1], extra[1])),
             torch.cat((original[2], extra[2])))
    return train, (cal["heads"], torch.cat(val_state), torch.cat(val_map), cal_y), external


def test(module, calibration, weight, single, device, gain):
    values = []
    with torch.inference_mode():
        for offset in range(0, len(calibration[-1]), 128):
            part = [entry[offset:offset + 128].to(device) for entry in calibration[:3]]
            logits = module(*part, weight, single, gain)
            values.append(logits.topk(5, 1).indices.cpu().numpy())
    return score(np.concatenate(values), calibration[-1])


def fit(args, ids, labels, masks, configs, teacher, single, weight, device, provenance):
    file = args.out / "cross-frozen.pt"
    if file.exists():
        raise FileExistsError("The global memory comparison is already frozen")
    train, cal, external = banks(args, ids, labels, masks, configs, teacher, provenance)
    heads, state, spatial, labels, guide = train
    locked, trials = {}, {}
    for mode in ("global_query", "cross", "cross_adapt"):
        torch.manual_seed(581)
        branch = CrossReadout(mode).to(device)
        optimizer = torch.optim.AdamW(branch.parameters(), lr=0.0008, weight_decay=0.025)
        candidates = []
        for epoch in range(1, 9):
            branch.train()
            for batch in torch.randperm(len(labels)).split(96):
                scores, features, geometry = (value[batch].to(device) for value in (heads, state, spatial))
                with torch.no_grad():
                    untouched = decide(scores, single).clamp_min(1e-12).log()
                logits = branch(scores, features, geometry, weight, single, 1.0)
                loss = objective(logits, guide[batch].to(device), labels[batch].to(device), untouched, "weighted")
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            if epoch not in (1, 3, 5, 8):
                continue
            branch.eval()
            for gain in (.2, .4, .7, 1.0, 1.25):
                result = test(branch, cal, weight, single, device, gain)
                print("GLOBAL_CROSS", mode, epoch, gain, result["hits1"], result["hits5"], flush=True)
                candidates.append({"mode": mode, "gain": gain, "epoch": epoch, "calibration": result, "state": serialize(branch)})
        locked[mode] = max(candidates, key=lambda result: (result["calibration"]["hits1"], -result["gain"]))
        trials[mode] = [{key: val for key, val in record.items() if key != "state"} for record in candidates]
    variants = {"global_query": locked["global_query"], "cross_memory": max(
                (locked["cross"], locked["cross_adapt"]), key=lambda proposal: proposal["calibration"]["hits1"])}
    torch.save({"provenance": provenance, "variants": variants}, file)
    write_json(args.out / "cross-fit.json", {"provenance": provenance, "external": external, "trials": trials,
                                            "winners": {name: {key: value for key, value in plan.items() if key != "state"}
                                                        for name, plan in variants.items()}})


def evaluate(args, rows, ids, labels, masks, single, weight, device, provenance):
    file = args.out / "cross-frozen.pt"
    snapshot = torch.load(file, map_location="cpu", weights_only=True)
    if snapshot["provenance"] != provenance:
        raise ValueError("The global-memory sources differ from the frozen run")
    predictions = load_comparisons(args.comparisons, rows)
    trained = {}
    for name, plan in snapshot["variants"].items():
        branch = CrossReadout(plan["mode"]).to(device).eval()
        branch.load_state_dict({key: torch.tensor(value) for key, value in plan["state"].items()}, strict=True)
        predictions[name] = np.empty((len(ids), 5), dtype=np.int16)
        trained[name] = (branch, plan["gain"])
    actual = trace_sections(args.trace, ids, ("heads",))
    with torch.inference_mode():
        for (section, fields), (same, state, spatial) in zip(actual, grab_shards(args, "validation", ids), strict=True):
            if section != same:
                raise ValueError("Readout shards do not match global memory")
            for offset in range(0, len(state), 128):
                bucket = slice(offset, offset + 128)
                sample = (fields["heads"][bucket].to(device), state[bucket].to(device), spatial[bucket].to(device))
                for name, (branch, gain) in trained.items():
                    rank = branch(*sample, weight, single, gain).topk(5, 1).indices.cpu().numpy()
                    start = section.start + offset
                    predictions[name][start:start + len(rank)] = rank
            print(f"GLOBAL_CROSS_EVAL {section.stop}/{len(rows)}", flush=True)
    budgets = {name: {"local_observations": 16 if name == "teacher" else 4, "full_forwards": 4 if name == "teacher" else 1}
               for name in predictions}
    dump_results(args, rows, labels, masks, predictions, budgets, {**provenance, "snapshot_sha256": sha256(file)})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("fit", "evaluate"), required=True)
    for key in ("data", "trace", "tokens", "spatial", "extra", "checkpoint", "single", "teacher", "comparisons", "out"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--caches", type=Path, nargs=4, required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    torch.set_num_threads(4)
    index = args.data / "validation-index.jsonl"
    seen = args.data / "full_seen.txt"
    rows = load_index(index)
    ids = np.asarray([row["validation_id"] for row in rows], dtype=np.int32)
    labels = np.asarray([row["class_index"] for row in rows], dtype=np.int64)
    masks = split_masks(rows, seen)
    single, teacher = current_plan(read_json(args.single)), previous_scheme(args.teacher)
    configs = [validate_cache(path, index, bool(i % 2), len(rows)) for i, path in enumerate(args.caches)]
    val = read_json(args.spatial / "validation" / "config.json")
    extra = read_json(args.spatial / "extra" / "config.json")
    if val["index_sha256"] != sha256(index) or val["checkpoint_sha256"] != sha256(args.checkpoint):
        raise ValueError("Global-memory validation inputs do not match")
    if extra["index_sha256"] != sha256(args.extra / "training-index.json"):
        raise ValueError("Global-memory extra images do not match")
    provenance = {"validation": val, "extra": extra, "seen_sha256": sha256(seen), "teacher_sha256": sha256(args.teacher),
                  "single_sha256": sha256(args.single), "comparison_sha256": sha256(args.comparisons),
                  "code_sha256": sha256(Path(__file__)), "tokens": [read_json(args.tokens / k / "config.json")
                                                                  for k in ("validation", "extra")]}
    device = torch.device(args.device)
    checkpoint = torch.load(args.checkpoint, weights_only=True, map_location="cpu")["model"]
    weight = checkpoint["focus_net.head.weight"].float().to(device)
    del checkpoint
    args.out.mkdir(parents=True, exist_ok=True)
    if args.phase == "fit":
        fit(args, ids, labels, masks, configs, teacher, single, weight, device, provenance)
    else:
        evaluate(args, rows, ids, labels, masks, single, weight, device, provenance)


if __name__ == "__main__":
    main()
