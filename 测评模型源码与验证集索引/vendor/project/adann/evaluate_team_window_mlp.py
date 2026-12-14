import argparse
import csv
from pathlib import Path
import warnings

import numpy as np
import torch

from evaluate_adaptive_readouts import read_json, write_json
from evaluate_adaptive_windows import archive, collect_fit, fit_policy, infer, load_parts, scores_for
from evaluate_full_second96 import load_index
from evaluate_learned_scale import sha256
from evaluate_window_selector_mlp import CANDIDATES, NeuralWindowDeiTS, WindowSelector, train


CONTROLS = ("fixed112", "fixed_second96", "learned_all_loose", "learned_late", "confidence_texture_span")
TERMINAL = {"recipe": "terminal_mean", "steps": [4], "heads": list(range(6)), "parameters": {}}


def dataset(args):
    rows = load_index(args.data / "validation-index.jsonl")
    with args.manifest.open(encoding="utf-8-sig", newline="") as stream:
        manifest = {r["filename"]: r for r in csv.DictReader(stream)}
    with args.split.open(encoding="utf-8-sig", newline="") as stream:
        split = {r["filename"]: r for r in csv.DictReader(stream)}
    if len(manifest) != 3665 or manifest.keys() != split.keys():
        raise ValueError("Expected the published 3,665-row project manifest and its original class split")
    purposes, groups = [], []
    for row in rows:
        name = row["filename"]
        if name not in manifest:
            purposes.append("")
            groups.append("")
            continue
        m, s = manifest[name], split[name]
        if m["wnid"] != row["wnid"] or s["class"] != row["wnid"] or s["size"] != m["group"]:
            raise ValueError(f"Class or size mismatch for {name}")
        purposes.append(s["split"])
        groups.append(m["group"])
    purposes = np.asarray(purposes)
    masks = {key: purposes == value for key, value in (("fit", "fit"), ("calibration", "calibration"), ("unseen", "test"))}
    masks["previously_used"] = masks["fit"] | masks["calibration"]
    if [masks[key].sum() for key in ("fit", "calibration", "unseen")] != [2065, 767, 762]:
        raise ValueError("Unexpected project split counts")
    labels = np.asarray([row["class_index"] for row in rows])
    label_sets = [set(labels[masks[key]]) for key in ("fit", "calibration", "unseen")]
    if any(label_sets[i] & label_sets[j] for i in range(3) for j in range(i)):
        raise ValueError("The fitting, calibration and testing classes must be disjoint")
    return rows, masks, labels, np.asarray(groups)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("collect", "train", "pilot", "select", "test", "summarize"), required=True)
    for name in ("data", "checkpoint", "manifest", "split", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    if not 0 <= args.part < args.parts:
        parser.error("part must be in [0, parts)")
    warnings.filterwarnings("ignore", message=r".*autocast.*")
    warnings.filterwarnings("ignore", message=r"Default grid_sample.*")
    torch.set_num_threads(3)
    args.out.mkdir(exist_ok=True, parents=True)
    rows, masks, labels, groups = dataset(args)
    fit, pilot, test = (np.flatnonzero(masks[key]) for key in ("fit", "calibration", "unseen"))
    if args.phase == "train":
        args.prior = args.out
        args.probe_parts = args.parts
        fit_policy(args, fit)
        train(args, fit)
        return
    selection = args.out / "team-selection.json"
    config = {"manifest":sha256(args.manifest), "split":sha256(args.split), "checkpoint":sha256(args.checkpoint),
              "script":sha256(Path(__file__)), "fit_n":len(fit), "calibration_n":len(pilot), "test_n":len(test),
              "comparison":"Four local observations, terminal classification, no learned readout fusion",
              "model":None if args.phase == "collect" else read_json(args.out / "mlp-training.json")}
    trials = (*CONTROLS, *CANDIDATES)
    if args.phase == "select":
        raw = load_parts(args, "pilot", pilot)
        scores = scores_for(pilot, raw, trials, labels, groups, masks["previously_used"], "pilot")
        ordered = sorted(CANDIDATES, key=lambda m: (-scores[m]["scores"]["all"]["terminal"]["top1"],m))
        active = [key for key in ordered if sum(scores[key]["changed_fraction_per_eye"]) / 4 >= 0.01]
        chosen = list(dict.fromkeys(ordered[:1] + active[:1]))
        write_json(selection, {"config":config, "selected":chosen, "pilot":scores,
                   "calibration_sha256":archive(args, rows, masks, pilot, groups, raw, trials, "pilot")})
        print("TEAM_SELECTED", chosen, flush=True)
        return
    if args.phase in ("test", "summarize"):
        frozen = read_json(selection)
        if frozen["config"] != config:
            raise ValueError("The project split, model or manifest changed after selection")
        trials = (*CONTROLS, *frozen["selected"])
    if args.phase == "summarize":
        raw = load_parts(args, "test", test)
        results = scores_for(test, raw, trials, labels, groups, masks["previously_used"], "test")
        write_json(args.out / "team-results.json", {**frozen, "test":results,
                   "prediction_sha256":archive(args, rows, masks, test, groups, raw, trials, "test")})
        print("TEAM_TEST_DONE", len(test), flush=True)
        return
    device = torch.device("cuda:0")
    model = NeuralWindowDeiTS()
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True)["model"], strict=True)
    if args.phase == "collect":
        model.eval().to(device)
        collect_fit(args, rows, np.array_split(fit, args.parts)[args.part], labels, model, TERMINAL, device)
        return
    frozen = torch.load(args.out / "window-mlp.pt", map_location="cpu", weights_only=True)
    model.selector = WindowSelector(frozen["mean"].shape[1])
    model.selector.load_state_dict(frozen["state"])
    model.selector_mean = frozen["mean"].to(device)
    model.selector_std = frozen["std"].to(device)
    with np.load(args.out / "learned.npz", allow_pickle=False) as f:
        model.learned = {key: torch.from_numpy(f[key]).to(device) for key in f.files}
    model.eval().to(device)
    chosen = pilot if args.phase == "pilot" else test
    infer(args, rows, np.array_split(chosen, args.parts)[args.part], labels, model, TERMINAL, device, trials, args.phase)


if __name__ == "__main__":
    main()
