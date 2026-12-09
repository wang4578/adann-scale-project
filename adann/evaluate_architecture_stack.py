import argparse
from itertools import product
from pathlib import Path

import numpy as np
import torch

from collect_architecture_trace import score_heads
from compose_architecture_readout import Composite, combination
from distill_architecture_readout import dump_results, load_comparisons
from evaluate_adaptive_readouts import read_json, score, split_masks, write_json
from evaluate_full_second96 import load_index
from evaluate_learned_scale import build_batches, sha256
from evaluate_native_joint_architecture import RecurrentMemory
from evaluate_rgb_scale import MODEL_CONFIG, forward
from evaluate_view_fusion import current_plan, decide
from train_distilled_observation_policy import CorrectedPolicy, PositionCorrection
from train_native_recurrent_architecture import RecurrentUpdate


class StackedDeiTS(RecurrentMemory, CorrectedPolicy):
    pass


def snapshot(path, digest):
    value = torch.load(path, weights_only=True, map_location="cpu")
    if value["provenance"]["checkpoint_sha256"] != digest:
        raise ValueError(f"{path} was trained from a different backbone")
    return value["winner"]


def init_model(profile, device, base, snapshots):
    model = StackedDeiTS(**MODEL_CONFIG).eval()
    model.load_state_dict(base, strict=True)
    model.requires_grad_(False).to(device)
    if profile["loop"]:
        trained = snapshots["recurrent"]
        model.readout_update = RecurrentUpdate(model.feature_in_chans).eval().to(device)
        model.readout_update.load_state_dict({name: torch.as_tensor(value) for name, value in trained["state"].items()})
        model.strength = trained["strength"]
    if profile["actor"]:
        trained = snapshots["actor"]
        model.position_corrector = PositionCorrection(model.feature_in_chans).eval().to(device)
        model.position_corrector.load_state_dict(trained["weights"], strict=True)
        model.position_strength = trained["strength"]
    if profile["encoder"] != "original":
        trained = snapshots[profile["encoder"]]
        with torch.no_grad():
            for name, pair in trained["weights"].items():
                delta = pair["expand"].to(device) @ pair["reduce"].to(device)
                model.get_submodule(name).weight.add_(delta, alpha=trained["strength"])
    return model


def ranks(args, rows, model, profile, plan, combiner, fusion, device):
    paths = [args.data / row["relative_path"] for row in rows]
    output = []
    with torch.inference_mode():
        for _, tensor in build_batches(paths, 64):
            batch = forward(model, tensor.to(device), 4, device)
            if len(batch["actions"]) != 4:
                raise ValueError("The stack must make exactly four observations")
            heads = score_heads(batch)
            if profile["loop"]:
                components = combiner.scores(heads, batch["memory"], batch["positions"], batch["tokens"], batch["spatial"])
                values = combination(*components, fusion)
            else:
                values = decide(heads, plan)
            output.append(values.topk(5, 1).indices.to(torch.int16).cpu().numpy())
    return np.concatenate(output)


def fit(args, rows, labels, masks, plan, composite, fusion, device, base, trained, provenance):
    frozen = args.out / "stack-frozen.json"
    if frozen.is_file():
        raise FileExistsError(frozen)
    calibration = masks["calibration"]
    cases = [row for row, keep in zip(rows, calibration, strict=True) if keep]
    encoders = [value for value in ("original", "merged", "multi_teacher", "continued")
                if value == "original" or value in trained]
    actors = [False, True] if "actor" in trained else [False]
    trials = []
    for encoder, loop, actor in product(encoders, (False, True), actors):
        profile = {"encoder": encoder, "loop": loop, "actor": actor}
        model = init_model(profile, device, base, trained)
        result = score(ranks(args, cases, model, profile, plan, composite, fusion, device), labels[calibration])
        trials.append({**profile, "calibration": result})
        print("STACK_CAL", profile, result, flush=True)
        del model
    selected = max(trials, key=lambda entry: (entry["calibration"]["hits1"], entry["calibration"]["hits5"],
                                               -(int(entry["loop"]) + int(entry["actor"]) +
                                                 int(entry["encoder"] != "original"))))
    write_json(frozen, {"trials": trials, "winner": selected, "provenance": provenance})
    print("STACK_LOCK", selected, flush=True)


def evaluate(args, rows, ids, labels, masks, plan, composite, fusion, device, base, trained, provenance):
    frozen = args.out / "stack-frozen.json"
    saved = read_json(frozen)
    if saved["provenance"] != provenance:
        raise ValueError("The evaluation stack differs from the locked profile")
    choice = saved["winner"]
    model = init_model(choice, device, base, trained)
    results = []
    for start in range(0, len(rows), 1024):
        stop = min(start + 1024, len(rows))
        path = args.out / f"stack-{start//1024:03d}.npz"
        if not path.is_file():
            value = ranks(args, rows[start:stop], model, choice, plan, composite, fusion, device)
            with path.with_suffix(".partial").open("wb") as file:
                np.savez(file, ids=ids[start:stop], value=value)
            path.with_suffix(".partial").replace(path)
        with np.load(path, allow_pickle=False) as data:
            np.testing.assert_array_equal(ids[start:stop], data["ids"])
            results.append(data["value"])
        print(f"STACK_FULL {stop}/{len(rows)}", flush=True)
    forecasts = load_comparisons(args.comparisons, rows)
    forecasts["architectural_stack"] = np.concatenate(results)
    budgets = {name: {"full_forwards": 4 if name == "teacher" else 1, "local_observations": 16 if name == "teacher" else 4}
               for name in forecasts}
    budgets["architectural_stack"].update(loop_and_memory=choice["loop"], actor_correction=choice["actor"],
                                          merged_encoder=choice["encoder"])
    dump_results(args, rows, labels, masks, forecasts, budgets, {**provenance, "snapshot_sha256": sha256(frozen)})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("fit", "evaluate"), required=True)
    for name in ("data", "checkpoint", "single", "recurrent", "joint", "student", "embedding", "state", "cross",
                 "comparisons", "out", "manifest", "actor", "merged", "multi_teacher", "continued"):
        parser.add_argument(f"--{name.replace('_','-')}", type=Path,
                            required=name not in ("manifest", "actor", "merged", "multi_teacher", "continued"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    device = torch.device("cuda:0")
    index, seen = args.data / "validation-index.jsonl", args.data / "full_seen.txt"
    rows = load_index(index)
    ids = np.asarray([row["validation_id"] for row in rows], dtype=np.int32)
    labels = np.asarray([row["class_index"] for row in rows], dtype=np.int64)
    masks = split_masks(rows, seen)
    source = ("checkpoint", "single", "recurrent", "joint", "student", "embedding", "state", "cross", "comparisons",
              "actor", "merged", "multi_teacher", "continued")
    provenance = {key: sha256(getattr(args, key)) for key in source if getattr(args, key)}
    provenance.update(index=sha256(index), seen=sha256(seen), code=sha256(Path(__file__)))
    trained = {key: snapshot(getattr(args, key), provenance["checkpoint"]) for key in
               ("recurrent", "actor", "merged", "multi_teacher", "continued") if getattr(args, key)}
    base = torch.load(args.checkpoint, map_location="cpu", weights_only=True)["model"]
    plan = current_plan(read_json(args.single))
    composite = Composite(args, plan, device)
    fusion = read_json(args.joint)["winner"]
    args.out.mkdir(parents=True, exist_ok=True)
    if args.phase == "fit":
        fit(args, rows, labels, masks, plan, composite, fusion, device, base, trained, provenance)
    else:
        evaluate(args, rows, ids, labels, masks, plan, composite, fusion, device, base, trained, provenance)


if __name__ == "__main__":
    main()
