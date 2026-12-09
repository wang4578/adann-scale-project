import argparse
import csv
from pathlib import Path
import warnings

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from evaluate_adaptive_readouts import read_json, split_masks, write_json
from evaluate_adaptive_windows import ACTIONS, SIDES, AdaptiveWindowDeiTS, archive, infer, load_parts, scores_for
from evaluate_full_second96 import load_index
from evaluate_learned_scale import sha256
from evaluate_view_fusion import current_plan


CANDIDATES = {"mlp_all_002": (0.02, 0), "mlp_all_006": (0.06, 0), "mlp_all_010": (0.10, 0),
              "mlp_late_002": (0.02, 2), "mlp_last_002": (0.02, 3)}
BASELINES = ("fixed112", "learned_all_loose", "learned_late")


class WindowSelector(nn.Module):
    def __init__(self, features):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(features + 4, 64), nn.LayerNorm(64), nn.GELU(),
                                    nn.Dropout(0.10), nn.Linear(64, 32), nn.GELU(),
                                    nn.Linear(32, len(ACTIONS)))
        nn.init.zeros_(self.layers[-1].bias)
        nn.init.normal_(self.layers[-1].weight, std=0.01)

    def forward(self, x, step):
        code = F.one_hot(step, num_classes=4).to(x.dtype)
        return self.layers(torch.cat((x, code), dim=-1))


class NeuralWindowDeiTS(AdaptiveWindowDeiTS):
    def __init__(self):
        super().__init__()
        self.selector = None
        self.selector_mean = None
        self.selector_std = None

    def choose(self, images, center, candidates, feasible, max_side, step, features):
        if self.method not in CANDIDATES:
            return super().choose(images, center, candidates, feasible, max_side, step, features)
        threshold, first = CANDIDATES[self.method]
        original = center.new_full((len(center),), 112)
        if step < first:
            return original
        x = self.describe(images, center, candidates, max_side)[0]
        scaled = ((x - self.selector_mean[step]) / self.selector_std[step]).clamp(-6, 6)
        step_ids = torch.full((len(x),), step, dtype=torch.long, device=x.device)
        utility = self.selector(scaled, step_ids).masked_fill(~feasible[:, ACTIONS], -torch.inf)
        best, slot = utility.max(1)
        return torch.where(best > threshold, candidates[list(ACTIONS)][slot], original)


def train(args, expected):
    blocks = []
    for p in range(args.probe_parts):
        with np.load(args.prior / f"probe-{p}.npz", allow_pickle=False) as f:
            blocks.append(tuple(f[key] for key in ("ids", "features", "feasible", "utility")))
    ids, x, legal, utility = (np.concatenate(items) for items in zip(*blocks))
    np.testing.assert_array_equal(ids, expected)
    if not np.isfinite(x).all() or not np.isfinite(utility).all():
        raise ValueError("Nonfinite view measurements")
    x = torch.from_numpy(x)
    initial_mean = x.mean(0)
    initial_std = x.std(0, unbiased=False).clamp_min(1e-3)
    features = ((x - initial_mean) / initial_std).clamp(-6, 6).flatten(0, 1)
    steps = torch.arange(4).repeat(len(x))
    legal = torch.from_numpy(legal).flatten(0, 1)
    utility = torch.from_numpy(utility).flatten(0, 1)
    destination = args.out / "window-mlp.pt"
    if destination.exists():
        raise FileExistsError(destination)
    torch.manual_seed(4158)
    network = WindowSelector(features.shape[1])
    optim = torch.optim.AdamW(network.parameters(), lr=8e-4, weight_decay=5e-3)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=24, eta_min=8e-5)
    for epoch in range(24):
        running = 0.0
        batches = torch.randperm(len(features)).split(384)
        for batch in batches:
            optim.zero_grad(set_to_none=True)
            score = network(features[batch], steps[batch])
            target = utility[batch]
            legal_actions = legal[batch]
            weights = 1 + target.abs().clamp_max(1.5)
            loss = (F.smooth_l1_loss(score, target, beta=0.20, reduction="none") * weights)[legal_actions].mean()
            loss.backward()
            optim.step()
            running += loss.item()
        decay.step()
        if epoch in (0, 7, 15, 23):
            print("MLP_TRAIN", epoch + 1, round(running / len(batches), 6), flush=True)
    torch.save({"state": network.state_dict(), "mean": initial_mean, "std": initial_std}, destination)
    write_json(args.out / "mlp-training.json", {"trained_images":len(ids), "stage_contexts":len(features),
               "legal_action_targets":int(legal.sum()), "epochs":24, "parameters":sum(p.numel() for p in network.parameters()),
               "feature_dim":features.shape[1], "actions":[SIDES[i] for i in ACTIONS],
               "weights_sha256":sha256(destination), "training_source":str(Path(__file__).name)})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("train", "pilot", "select", "full", "summarize"), required=True)
    for flag in ("data", "checkpoint", "fusion", "manifest", "prior", "out"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=4)
    parser.add_argument("--probe-parts", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    if not 0 <= args.part < args.parts:
        parser.error("part must be in [0, parts)")
    warnings.filterwarnings("ignore", message=r".*autocast.*")
    warnings.filterwarnings("ignore", message=r"Default grid_sample.*")
    torch.set_num_threads(3)
    args.out.mkdir(parents=True, exist_ok=True)
    rows = load_index(args.data / "validation-index.jsonl")
    masks = split_masks(rows, args.data / "full_seen.txt")
    labels = np.asarray([r["class_index"] for r in rows], dtype=np.int64)
    with args.manifest.open(encoding="utf-8-sig", newline="") as source:
        names = {r["filename"]:r["group"] for r in csv.DictReader(source)}
    groups = np.asarray([names.get(row["filename"], "") for row in rows])
    fit = np.flatnonzero(masks["fit"])
    pilot = np.flatnonzero(masks["calibration"])
    full = np.arange(len(rows))
    if args.phase == "train":
        train(args, fit)
        return
    phase = args.phase
    frozen = args.out / "mlp-selection.json"
    train_info = read_json(args.out / "mlp-training.json")
    provenance = {"fit_n":len(fit), "pilot_n":len(pilot), "holdout_n":int(masks["unseen"].sum()),
                  "side_candidates":[SIDES[i] for i in ACTIONS], "source":sha256(Path(__file__)),
                  "checkpoint":sha256(args.checkpoint), "fusion":sha256(args.fusion),
                  "archived_probes":str(args.prior), "new_model":train_info, "choices":{k:list(v) for k,v in CANDIDATES.items()}}
    candidates = (*BASELINES, *CANDIDATES)
    if phase == "select":
        stored = load_parts(args, "pilot", pilot)
        pilot_scores = scores_for(pilot, stored, candidates, labels, groups, masks["previously_used"], "pilot")
        winner = max(CANDIDATES,key=lambda name:(pilot_scores[name]["scores"]["all"]["fused"]["top1"],
                    pilot_scores[name]["scores"]["all"]["terminal"]["top1"],name))
        write_json(frozen, {"selected":winner, "pilot":pilot_scores, "config":provenance,
                            "pilot_prediction_sha256":archive(args, rows, masks, pilot, groups, stored, candidates, "pilot")})
        print("MLP_SELECTED", winner, flush=True)
        return
    if phase in ("full", "summarize"):
        decision = read_json(frozen)
        if decision["config"] != provenance:
            raise ValueError("The frozen configuration changed")
        candidates = (*BASELINES, decision["selected"])
    if phase == "summarize":
        stored = load_parts(args, "full", full)
        outcome = scores_for(full, stored, candidates, labels, groups, masks["previously_used"], "full")
        write_json(args.out / "window-results.json", {**decision, "full":outcome,
                   "prediction_sha256":archive(args, rows, masks, full, groups, stored, candidates, "full")})
        print("MLP_FULL_DONE", len(full), flush=True)
        return
    device = torch.device("cuda:0")
    model = NeuralWindowDeiTS()
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True)["model"], strict=True)
    state = torch.load(args.out / "window-mlp.pt", map_location="cpu", weights_only=True)
    model.selector = WindowSelector(state["mean"].shape[1])
    model.selector.load_state_dict(state["state"])
    model.selector_mean = state["mean"].to(device)
    model.selector_std = state["std"].to(device)
    with np.load(args.prior / "learned.npz", allow_pickle=False) as f:
        model.learned = {key:torch.from_numpy(f[key]).to(device) for key in f.files}
    model.eval().to(device)
    plan = current_plan(read_json(args.fusion))
    indices = pilot if phase == "pilot" else full
    infer(args, rows, np.array_split(indices, args.parts)[args.part], labels, model, plan, device, candidates, phase)


if __name__ == "__main__":
    main()
