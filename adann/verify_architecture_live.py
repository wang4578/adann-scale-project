import argparse
from functools import partial
from pathlib import Path
import warnings

import numpy as np
import torch

from collect_architecture_trace import initialize, score_heads
from distill_architecture_readout import restore as restore_student, student_input
from evaluate_adaptive_readouts import read_json, write_json
from evaluate_full_second96 import load_index
from evaluate_learned_scale import build_batches, sha256
from evaluate_rgb_scale import forward
from evaluate_view_fusion import current_plan, decide
from train_architecture_gate import readout, restore as restore_gate
from train_architecture_memory import open_model, readout_inputs


def check(checks, name, actual, replay):
    entry = checks.setdefault(name, {"images": 0, "top1_disagreements": 0, "max_abs_score_delta": 0.0})
    entry["images"] += len(actual)
    entry["top1_disagreements"] += int((actual.argmax(1) != replay.argmax(1)).sum())
    entry["max_abs_score_delta"] = max(entry["max_abs_score_delta"], (actual - replay).abs().max().item())


def verify(args):
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", message="Default grid_sample")
    torch.set_num_threads(4)
    device = torch.device("cuda:0")
    config = read_json(args.trace / "config.json")
    index = args.data / "validation-index.jsonl"
    if sha256(index) != config["index_sha256"] or sha256(args.checkpoint) != config["checkpoint_sha256"]:
        raise ValueError("The live reproduction inputs differ from the traced checkpoint or data")
    rows = load_index(index)
    model = initialize(args.checkpoint, device)
    single = current_plan(read_json(args.single))
    plans = torch.load(args.gates, map_location="cpu", weights_only=True)["variants"]
    memory = torch.load(args.memory, map_location="cpu", weights_only=True)["plans"]
    students = torch.load(args.students, map_location="cpu", weights_only=True)["frozen"]
    gates = {name: restore_gate(plan, device) for name, plan in plans.items()}
    decoders = {name: open_model(plan, device) for name, plan in memory.items()}
    kd = {name: restore_student(plan).to(device) for name, plan in students.items()}
    parameters = (model.focus_net.head.weight, model.focus_net.head.bias)
    checks = {}
    batch = config["batch_size"]
    for shard_no in (0, 19, 45):
        start = shard_no * config["width"]
        selected = rows[start:start + batch]
        paths = [args.data / row["relative_path"] for row in selected]
        with np.load(args.trace / f"trace-{shard_no:03d}.npz", allow_pickle=False) as array:
            np.testing.assert_array_equal(array["ids"][:batch], [row["validation_id"] for row in selected])
            data = {key: torch.from_numpy(array[key][:batch]).to(device)
                    for key in ("actions", "before", "delta", "heads", "memory", "positions")}
        (_, images), = build_batches(paths, batch)
        with torch.inference_mode():
            inputs = images.to(device)
            model.gate = None
            baseline = forward(model, inputs, 4, device)
            live_heads = score_heads(baseline)
            assert len(baseline["actions"]) == 4
            torch.testing.assert_close(live_heads, data["heads"], atol=0, rtol=0)
            torch.testing.assert_close(torch.stack(baseline["actions"], 1).float(), data["actions"], atol=0, rtol=0)
            for name, plan in plans.items():
                model.gate = partial(gates[name].forward, scale=plan["scale"])
                actual = forward(model, inputs, 4, device)
                torch.testing.assert_close(torch.stack(actual["actions"], 1).float(), data["actions"], atol=0, rtol=0)
                current = decide(score_heads(actual), single)
                cached, _ = readout(model, gates[name], data["before"], data["delta"], data["heads"], single, plan["scale"])
                check(checks, f"gate_{name}", current, cached)
            for name, plan in memory.items():
                observed = readout_inputs(live_heads, baseline["memory"], baseline["positions"], single, *parameters, name)
                shared = readout_inputs(data["heads"], data["memory"], data["positions"], single, *parameters, name)
                check(checks, f"memory_{name}", decoders[name](*observed, plan["strength"]),
                      decoders[name](*shared, plan["strength"]))
            for name, plan in students.items():
                current = kd[name](*student_input(live_heads, single), plan["strength"]).cpu()
                cached = restore_student(plan)(*student_input(data["heads"].cpu(), single), plan["strength"])
                check(checks, f"student_{name}", current, cached)
    result = {"gpu": torch.cuda.get_device_name(device), "observation_count": 4,
              "original_heads_and_actions_exact": True, "checks": checks,
              "gate_sha256": sha256(args.gates), "memory_sha256": sha256(args.memory),
              "student_sha256": sha256(args.students)}
    write_json(args.out, result)
    print(result, flush=True)
    if any(item["top1_disagreements"] for item in checks.values()):
        raise RuntimeError("Some live predictions differ from replay")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--single", type=Path, required=True)
    parser.add_argument("--gates", type=Path, required=True)
    parser.add_argument("--memory", type=Path, required=True)
    parser.add_argument("--students", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    verify(parser.parse_args())


if __name__ == "__main__":
    main()
