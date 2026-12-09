import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn

from evaluate_adaptive_readouts import read_json, score, split_masks, write_json
from evaluate_full_second96 import load_index
from evaluate_learned_scale import build_batches, sha256
from evaluate_tight_views import previous_scheme
from evaluate_view_fusion import current_plan, validate_cache
from train_distilled_observation_policy import augmented_target
from train_merged_distillation import create_model, distill, evaluate, merged, restore, saveable, trial_key
from train_native_recurrent_architecture import decoded, infer


def refine(args, rows, ids, labels, masks, single, teacher, cfg, device, provenance):
    output = args.out / "merged-frozen.pt"
    if output.exists():
        raise FileExistsError(output)
    paths, truth, base, soft, extra = augmented_target(args, ids, rows, labels, masks, single, teacher, cfg, provenance)
    reference = torch.load(args.warm_start, map_location="cpu", weights_only=True)
    for field in ("checkpoint_sha256", "teacher_sha256", "single_sha256", "index_sha256", "seen_sha256", "extra_sha256"):
        if reference["provenance"][field] != provenance[field]:
            raise ValueError(f"The starting model differs on {field}")
    inherited = reference["winner"]
    calibration = masks["calibration"]
    paths_cal = [args.data / r["relative_path"] for r, keep in zip(rows, calibration, strict=True) if keep]
    truth_cal = labels[calibration]
    torch.manual_seed(134)
    model, adapters = create_model(args, device)
    restore(adapters, inherited["weights"])
    with torch.no_grad():
        for layer in adapters.values():
            layer.expand.weight.mul_(inherited["strength"])
    parameters = [p for layer in adapters.values() for p in layer.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=0.00015, weight_decay=0.02)
    scaler = torch.amp.GradScaler("cuda", init_scale=128)
    with merged(model, adapters, 1):
        inherited_cal = score(infer(model, paths_cal, single, device), truth_cal)
    trials = [{"epoch": 0, "strength": 1.0, "calibration": inherited_cal}]
    print("REFINE_CAL", trials[-1], flush=True)
    winner = None
    for epoch in range(1, args.epochs + 1):
        generator = torch.Generator().manual_seed(500 + epoch)
        order = torch.randperm(len(paths), generator=generator)
        mirror = torch.rand(len(paths), generator=generator) < 0.20
        for block, indices in enumerate(order.split(args.batch_size * 6), start=1):
            for position, items in build_batches([paths[i] for i in indices.tolist()], args.batch_size):
                rows_fit = indices[position]
                imgs = items.to(device)
                flip = mirror[rows_fit].to(device)
                imgs = torch.where(flip[:, None, None, None], imgs.flip(-1), imgs)
                optimizer.zero_grad(set_to_none=True)
                logits = decoded(model, imgs, single)
                loss = distill(logits, soft[rows_fit].to(device), base[rows_fit].to(device), truth[rows_fit].to(device))
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(parameters, 0.7)
                scaler.step(optimizer)
                scaler.update()
            if block == 1 or block % 10 == 0:
                print("REFINE_TRAIN", epoch, min(block*args.batch_size*6, len(paths)), len(paths), loss.item(), flush=True)
        for strength in (0.65, 0.85, 1.0):
            with merged(model, adapters, strength):
                metrics = score(infer(model, paths_cal, single, device), truth_cal)
            trial = {"epoch": epoch, "strength": strength, "calibration": metrics}
            trials.append(trial)
            print("REFINE_CAL", trial, flush=True)
            if winner is None or trial_key(trial) > trial_key(winner):
                winner = {**trial, "weights": saveable(adapters)}
    if winner is None:
        raise ValueError("At least one fine-tuning epoch is required")
    torch.save({"provenance": provenance, "winner": winner}, output)
    selected = {key: val for key, val in winner.items() if key != "weights"}
    write_json(args.out / "merged-fit.json", {"provenance": provenance, "trials": trials, "winner": selected,
                                            "external": extra, "parameters": sum(p.numel() for p in parameters)})
    print("REFINE_LOCK", selected, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("fit", "evaluate"), required=True)
    for name in ("data", "extra", "checkpoint", "single", "teacher", "comparisons", "out", "manifest", "external",
                 "warm-start"):
        parser.add_argument(f"--{name}", type=Path, required=name not in ("manifest", "external"))
    parser.add_argument("--caches", type=Path, nargs=4, required=True)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=20)
    parser.add_argument("--epochs", type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(4)
    index, seen = args.data / "validation-index.jsonl", args.data / "full_seen.txt"
    rows = load_index(index)
    ids = np.asarray([row["validation_id"] for row in rows], dtype=np.int32)
    labels = np.asarray([row["class_index"] for row in rows], dtype=np.int64)
    masks = split_masks(rows, seen)
    cfg = [validate_cache(path, index, bool(i % 2), len(rows)) for i, path in enumerate(args.caches)]
    teacher, single = previous_scheme(args.teacher), current_plan(read_json(args.single))
    provenance = {name + "_sha256": sha256(getattr(args, name))
                  for name in ("checkpoint", "single", "teacher", "comparisons", "warm_start")}
    provenance.update(index_sha256=sha256(index), seen_sha256=sha256(seen), code_sha256=sha256(Path(__file__)),
                      extra_sha256=sha256(args.extra / "training-config.json"), epochs=args.epochs, rank=args.rank,
                      batch_size=args.batch_size, caches=cfg)
    if args.external:
        provenance["external_teacher_sha256"] = sha256(args.external / "fit-targets.json")
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    if args.phase == "fit":
        refine(args, rows, ids, labels, masks, single, teacher, cfg, device, provenance)
    else:
        evaluate(args, rows, ids, labels, masks, single, device, provenance)


if __name__ == "__main__":
    main()
