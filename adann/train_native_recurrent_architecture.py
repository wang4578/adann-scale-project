import argparse
from pathlib import Path
import time
import warnings

import numpy as np
import torch
from torch import nn
from torch.nn.functional import cosine_similarity, layer_norm

from distill_architecture_readout import dump_results, load_comparisons, serialize
from evaluate_adaptive_readouts import read_json, score, split_masks, write_json
from evaluate_full_second96 import load_index
from evaluate_learned_scale import build_batches, sha256
from evaluate_rgb_scale import MODEL_CONFIG
from evaluate_scale_views import combined_shards
from evaluate_tight_views import previous_scheme
from evaluate_view_fusion import current_plan, decide, validate_cache
from models.dynamic_deitS import dynamic_deitS
from train_architecture_targeted import objective, read_extra


class RecurrentUpdate(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.previous = nn.Linear(channels, 24, bias=False)
        self.incoming = nn.Linear(channels, 24, bias=False)
        self.score = nn.Sequential(nn.Linear(53, 48), nn.SiLU(), nn.Linear(48, 1))
        self.project = nn.Sequential(nn.Linear(channels, 32, bias=False), nn.GELU(),
                                     nn.Linear(32, channels, bias=False))
        nn.init.zeros_(self.score[-1].weight)
        nn.init.zeros_(self.score[-1].bias)
        nn.init.zeros_(self.project[-1].weight)

    def forward(self, state, delta, step, strength):
        with torch.autocast(device_type=state.device.type, enabled=False):
            s, d = state.float(), delta.float()
            dims = (s.shape[-1],)
            sn, dn = layer_norm(s, dims), layer_norm(d, dims)
            grid_side = int(s.shape[1] ** 0.5)
            xy = torch.linspace(-1, 1, grid_side, device=s.device)
            xy = torch.stack(torch.meshgrid(xy, xy, indexing="ij"), -1).reshape(1, -1, 2)
            rms = d.square().mean(-1, keepdim=True).clamp_min(1e-8).sqrt()
            logs = torch.cat((rms.log1p(), cosine_similarity(s, d, dim=-1).unsqueeze(-1),
                              s.new_full((*s.shape[:2], 1), step / 3)), dim=-1)
            conditional = torch.cat((self.previous(sn), self.incoming(dn), logs, xy.expand(len(s), -1, -1)), -1)
            weight = 1 + 0.35 * strength * self.score(conditional).tanh()
            more = 0.25 * strength * self.project(dn) * rms
            return delta * weight.to(delta.dtype) + more.to(delta.dtype) + state


class RecurrentDeiTS(dynamic_deitS):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.readout_update = None
        self.strength = 1.0

    def update_observation(self, state, delta, local_tokens, crop_grid, step):
        if self.readout_update is None or self.strength == 0:
            return super().update_observation(state, delta, local_tokens, crop_grid, step)
        return self.readout_update(state, delta, step, self.strength)


def create_model(args, device, state=None):
    module = RecurrentDeiTS(**MODEL_CONFIG).eval().to(device)
    module.load_state_dict(torch.load(args.checkpoint, weights_only=True, map_location="cpu")["model"], strict=True)
    module.requires_grad_(False)
    module.readout_update = RecurrentUpdate(module.feature_in_chans).to(device)
    if state is not None:
        module.readout_update.load_state_dict({key: torch.tensor(value) for key, value in state.items()}, strict=True)
    return module


def decoded(model, images, single):
    with torch.autocast(device_type=images.device.type, enabled=True):
        evidence = model(images, seq_l=4)
    heads = torch.stack([*evidence["x_glance"], *evidence["x_focus"], evidence["outputs_reg_focus_net"]], 1).float()
    return decide(heads, single).clamp_min(1e-12).log()


def data_effects(args, rows, ids, labels, masks, single, teacher, caches, configs, provenance):
    train = masks["fit"]
    first = []
    for span, heads, _ in combined_shards(caches, ids, configs):
        original = torch.from_numpy(heads[train[span]])
        first.append((decide(original[:, :6], single).clamp_min(1e-12).log(),
                      decide(original[:, teacher["heads"]], teacher)))
    baseline, targets = (torch.cat(feature) for feature in zip(*first))
    root_paths = [args.data / row["relative_path"] for row, keep in zip(rows, train, strict=True) if keep]
    extra, information = read_extra(args.extra, provenance["teacher_sha256"])
    e_index = read_json(args.extra / "training-index.json")
    classes = [[] for _ in range(1000)]
    for i, row in enumerate(e_index):
        classes[row["class_index"]].append(i)
    extra_ids = sorted(i for group in classes for i in sorted(group, key=lambda i: e_index[i]["sha256"])[:-2])
    root_paths.extend(args.extra / e_index[i]["relative_path"] for i in extra_ids)
    e_base = decide(extra[0]["heads"], single).clamp_min(1e-12).log()
    return root_paths, torch.cat((torch.from_numpy(labels[train]), extra[1])), torch.cat((baseline, e_base)), torch.cat((targets, extra[2])), information


def infer(model, paths, single, device, batch=64):
    predicted = []
    with torch.inference_mode():
        for _, images in build_batches(paths, batch):
            value = decoded(model, images.to(device), single)
            predicted.append(value.topk(5, 1).indices.to(torch.int16).cpu().numpy())
    return np.concatenate(predicted)


def train(args, rows, ids, labels, masks, single, teacher, caches, configs, device, provenance):
    output = args.out / "recurrent-frozen.pt"
    if output.exists():
        raise FileExistsError("The recurrent state update is already locked")
    paths, target, baseline, soft, external = data_effects(args, rows, ids, labels, masks, single, teacher,
                                                          caches, configs, provenance)
    calibration = [args.data / row["relative_path"] for row, take in zip(rows, masks["calibration"], strict=True) if take]
    answers = labels[masks["calibration"]]
    torch.manual_seed(771)
    model = create_model(args, device)
    optimizer = torch.optim.AdamW(model.readout_update.parameters(), lr=0.0004, weight_decay=0.02)
    amp = torch.amp.GradScaler("cuda", init_scale=128)
    history = []
    for epoch in range(1, args.epochs + 1):
        started = time.monotonic()
        model.strength = 1.0
        ordering = torch.randperm(len(paths))
        for chunk_id, large in enumerate(ordering.split(args.batch_size * 8)):
            blocks = build_batches([paths[i] for i in large.tolist()], args.batch_size)
            for relative, imgs in blocks:
                selected = large[relative]
                images = imgs.to(device)
                posterior = soft[selected].to(device)
                old = baseline[selected].to(device)
                answer = target[selected].to(device)
                optimizer.zero_grad()
                new = decoded(model, images, single)
                loss = objective(new, posterior, answer, old, "weighted")
                anchor = ((new - old).square() * old.softmax(1)).sum(1).mean()
                amp.scale(loss + 0.01 * anchor).backward()
                amp.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.readout_update.parameters(), 1.0)
                amp.step(optimizer)
                amp.update()
            if chunk_id == 0 or (chunk_id + 1) % 12 == 0:
                print(f"RECURRENT_TRAIN {epoch} {min((chunk_id+1)*args.batch_size*8,len(paths))}/{len(paths)} "
                      f"{time.monotonic()-started:.1f}s", flush=True)
        for strength in (0.35, 0.7, 1.0):
            model.strength = strength
            inferred = infer(model, calibration, single, device)
            entry = score(inferred, answers)
            history.append({"epoch": epoch, "strength": strength, "calibration": entry,
                            "state": serialize(model.readout_update)})
            print("RECURRENT_CAL", epoch, strength, entry, flush=True)
    chosen = max(history, key=lambda item: (item["calibration"]["hits1"], -item["strength"]))
    torch.save({"provenance": provenance, "winner": chosen}, output)
    write_json(args.out / "recurrent-fit.json", {"provenance": provenance, "external": external,
                                                 "trials": [{k: v for k, v in item.items() if k != "state"} for item in history],
                                                 "winner": {k: v for k, v in chosen.items() if k != "state"}})


def evaluate(args, rows, ids, labels, masks, single, device, provenance):
    snapshot_path = args.out / "recurrent-frozen.pt"
    snapshot = torch.load(snapshot_path, map_location="cpu", weights_only=True)
    if provenance != snapshot["provenance"]:
        raise ValueError("The native evaluation inputs differ from the fit")
    winner = snapshot["winner"]
    model = create_model(args, device, winner["state"])
    model.strength = winner["strength"]
    forecasts = []
    for start in range(0, len(rows), 1024):
        section = rows[start:start + 1024]
        filename = args.out / f"recurrent-{start//1024:03d}.npz"
        if not filename.exists():
            predicted = infer(model, [args.data / row["relative_path"] for row in section], single, device)
            temporary = filename.with_suffix(".staged")
            with temporary.open("wb") as output:
                np.savez(output, ids=ids[start:start + len(section)], top=predicted)
            temporary.replace(filename)
        with np.load(filename, allow_pickle=False) as data:
            np.testing.assert_array_equal(data["ids"], ids[start:start + len(section)])
            forecasts.append(data["top"])
        print(f"RECURRENT_EVAL {start+len(section)}/{len(rows)}", flush=True)
    ranks = load_comparisons(args.comparisons, rows)
    ranks["recurrent"] = np.concatenate(forecasts)
    budgets = {name: {"full_forwards": 4 if name == "teacher" else 1, "local_observations": 16 if name == "teacher" else 4}
               for name in ranks}
    dump_results(args, rows, labels, masks, ranks, budgets, {**provenance, "snapshot_sha256": sha256(snapshot_path)})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("fit", "evaluate"), required=True)
    for key in ("data", "extra", "checkpoint", "single", "teacher", "comparisons", "out"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--caches", type=Path, nargs=4, required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--epochs", type=int, default=2)
    args = parser.parse_args()
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", message="Default grid_sample")
    torch.set_num_threads(4)
    index, seen = args.data / "validation-index.jsonl", args.data / "full_seen.txt"
    rows = load_index(index)
    ids = np.asarray([row["validation_id"] for row in rows], dtype=np.int32)
    targets = np.asarray([row["class_index"] for row in rows], dtype=np.int64)
    masks = split_masks(rows, seen)
    single, teacher = current_plan(read_json(args.single)), previous_scheme(args.teacher)
    configs = [validate_cache(path, index, bool(i % 2), len(rows)) for i, path in enumerate(args.caches)]
    provenance = {"seen_sha256": sha256(seen), "index_sha256": sha256(index), "teacher_sha256": sha256(args.teacher),
                  "single_sha256": sha256(args.single), "checkpoint_sha256": sha256(args.checkpoint),
                  "extra_sha256": sha256(args.extra / "training-config.json"), "code_sha256": sha256(Path(__file__)),
                  "comparison_sha256": sha256(args.comparisons), "caches": configs,
                  "epochs": args.epochs, "training_batch_size": args.batch_size}
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    if args.phase == "fit":
        train(args, rows, ids, targets, masks, single, teacher, args.caches, configs, device, provenance)
    else:
        evaluate(args, rows, ids, targets, masks, single, device, provenance)


if __name__ == "__main__":
    main()
