import argparse
from pathlib import Path
import warnings

import numpy as np
from PIL import Image
import torch
from torch import nn
from torchvision.models import EfficientNet_V2_L_Weights, efficientnet_v2_l

from distill_architecture_readout import dump_results
from evaluate_adaptive_readouts import read_json, score, split_masks, write_json
from evaluate_full_second96 import load_index
from evaluate_learned_scale import build_batches, sha256
from evaluate_view_fusion import current_plan
from train_merged_distillation import create_model, distill, merged, restore, saveable, trial_key
from train_native_recurrent_architecture import decoded, infer
from verify_architecture_tables import read
from verify_view_results import ranked


def targets(args, paths, single, device, provenance):
    root = args.out / "targets"
    root.mkdir(exist_ok=True)
    config_path = root / "provenance.json"
    if config_path.is_file() and read_json(config_path) != provenance:
        raise ValueError("The existing fitting targets come from a different protocol")
    write_json(config_path, provenance)
    original, adapters = create_model(args, device)
    external = efficientnet_v2_l(weights=None).eval()
    external.load_state_dict(torch.load(args.teacher, map_location="cpu", weights_only=True), strict=True)
    external.requires_grad_(False).to(device, memory_format=torch.channels_last)
    transform = EfficientNet_V2_L_Weights.IMAGENET1K_V1.transforms()
    anchors, teachers = [], []
    with torch.inference_mode(), merged(original, adapters, 0):
        for start in range(0, len(paths), 384):
            stop = min(start + 384, len(paths))
            block = root / f"targets-{start//384:03d}.npz"
            if not block.is_file():
                before, strong = [], []
                for relative, images in build_batches(paths[start:stop], args.batch_size):
                    before.append(decoded(original, images.to(device), single).half().cpu().numpy())
                    inputs = []
                    for i in relative.tolist():
                        with Image.open(paths[start + i]) as image:
                            inputs.append(transform(image.convert("RGB")))
                    batch = torch.stack(inputs).to(device, memory_format=torch.channels_last)
                    with torch.autocast("cuda"):
                        logits = external(batch).float().log_softmax(1)
                    strong.append(logits.half().cpu().numpy())
                with block.with_suffix(".partial").open("wb") as stream:
                    np.savez(stream, baseline=np.concatenate(before), teacher=np.concatenate(strong))
                block.with_suffix(".partial").replace(block)
            with np.load(block, allow_pickle=False) as content:
                anchors.append(torch.from_numpy(content["baseline"]).float())
                teachers.append(torch.from_numpy(content["teacher"]).float())
            print(f"POOL_TARGETS {stop}/{len(paths)}", flush=True)
    anchor = torch.cat(anchors)
    teacher = torch.cat(teachers)
    if anchor.shape != (len(paths), 1000) or not (torch.isfinite(anchor).all() and torch.isfinite(teacher).all()):
        raise ValueError("Invalid training targets")
    blended = torch.logaddexp(anchor + np.log(0.25), teacher + np.log(0.75))
    return anchor, blended


def fit(args, data, fit_rows, cal_paths, answers, single, device, provenance):
    path = args.out / "pool-frozen.pt"
    if path.is_file():
        raise FileExistsError(path)
    paths = [args.training / row["relative_path"] for row in fit_rows]
    truth = torch.tensor([row["class_index"] for row in fit_rows], dtype=torch.long)
    anchor, teacher = targets(args, paths, single, device, provenance)
    torch.manual_seed(105)
    model, adapters = create_model(args, device)
    params = [p for layer in adapters.values() for p in layer.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=0.00025, weight_decay=0.03)
    scaler = torch.amp.GradScaler("cuda", init_scale=96)
    with merged(model, adapters, 0.0):
        baseline = score(infer(model, cal_paths, single, device), answers)
    trials = [{"epoch": 0, "strength": 0.0, "calibration": baseline}]
    winner = None
    for epoch in range(1, args.epochs + 1):
        generator = torch.Generator().manual_seed(118 + epoch)
        shuffled = torch.randperm(len(paths), generator=generator)
        flip = torch.rand(len(paths), generator=generator) < 0.20
        for step, chunk in enumerate(shuffled.split(args.batch_size * 6), start=1):
            for positions, images in build_batches([paths[i] for i in chunk.tolist()], args.batch_size):
                indices = chunk[positions]
                images = images.to(device)
                images = torch.where(flip[indices].to(device)[:, None, None, None], images.flip(-1), images)
                optimizer.zero_grad(set_to_none=True)
                logits = decoded(model, images, single)
                loss = distill(logits, teacher[indices].to(device), anchor[indices].to(device), truth[indices].to(device))
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(params, 0.7)
                scaler.step(optimizer)
                scaler.update()
            if step % 12 == 0 or step == 1:
                print(f"POOL_EPOCH {epoch} {min(step*args.batch_size*6,len(paths))}/{len(paths)} {loss.item():.5f}", flush=True)
        for strength in (0.30, 0.60, 1.0):
            with merged(model, adapters, strength):
                prediction = score(infer(model, cal_paths, single, device), answers)
            trial = {"epoch": epoch, "strength": strength, "calibration": prediction}
            trials.append(trial)
            if winner is None or trial_key(trial) > trial_key(winner):
                winner = {**trial, "weights": saveable(adapters)}
            print("POOL_CAL", trial, flush=True)
    if winner is None:
        raise ValueError("At least one training epoch is required")
    torch.save({"provenance": provenance, "winner": winner}, path)
    selected = {k: v for k, v in winner.items() if k != "weights"}
    write_json(args.out / "pool-fit.json", {"trials": trials, "winner": selected, "provenance": provenance,
                                          "fit_rows": len(fit_rows), "excluded_reserve": data["reserve"]})
    print("POOL_LOCK", selected, flush=True)


def evaluate(args, rows, index, labels, masks, single, device, provenance):
    destination = args.out / "pool-frozen.pt"
    frozen = torch.load(destination, weights_only=True, map_location="cpu")
    if frozen["provenance"] != provenance:
        raise ValueError("The locked encoder was trained under a different protocol")
    previous = read(args.hardware / "predictions.csv.gz")
    if any(row["filename"] != other["filename"] for row, other in zip(rows, previous, strict=True)):
        raise ValueError("The hardware baseline uses a different validation order")
    winner = frozen["winner"]
    model, adapters = create_model(args, device)
    restore(adapters, winner["weights"])
    outputs = []
    with merged(model, adapters, winner["strength"]):
        for start in range(0, len(rows), 1024):
            stop = min(start + 1024, len(rows))
            paths = [args.data / row["relative_path"] for row in index[start:stop]]
            outputs.append(infer(model, paths, single, device))
            print(f"POOL_FULL {stop}/{len(rows)}", flush=True)
    ranks = {name: ranked(previous, name) for name in ("original", "baseline", "recurrent_joint")}
    ranks["pool_distilled"] = np.concatenate(outputs)
    budget = {name: {"full_forwards": 1, "local_observations": 4} for name in ranks}
    budget["pool_distilled"]["additional_inference_layers"] = 0
    dump_results(args, rows, labels, masks, ranks, budget,
                 {**provenance, "checkpoint_frozen_sha256": sha256(destination),
                  "hardware_reference_sha256": sha256(args.hardware / "predictions.csv.gz")})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("fit", "evaluate"), required=True)
    for key in ("data", "index", "seen", "checkpoint", "single", "teacher", "training", "hardware", "manifest", "out"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", message="Default grid_sample")
    torch.set_num_threads(4)
    rows = load_index(args.index)
    local = load_index(args.data / "validation-index.jsonl")
    if any((row["filename"], row["class_index"]) != (other["filename"], other["class_index"])
           for row, other in zip(rows, local, strict=True)):
        raise ValueError("The local dataset order differs")
    labels = np.asarray([row["class_index"] for row in rows])
    masks = split_masks(rows, args.seen)
    table = read_json(args.training / "fit-index.json")
    info = read_json(args.training / "deduplication.json")
    if (len(table) != info["kept"] or info["reserve"] != 2000
            or sha256(args.data / "validation-index.jsonl") != info["original_index_sha256"]):
        raise ValueError("The fitting pool provenance differs")
    provenance = {key: sha256(getattr(args, key)) for key in ("index", "seen", "checkpoint", "single", "teacher")}
    provenance.update(code=sha256(Path(__file__)), pool=sha256(args.training / "fit-index.json"),
                      training_protocol=sha256(args.training / "deduplication.json"), rank=args.rank,
                      epochs=args.epochs, batch_size=args.batch_size, torch=str(torch.__version__),
                      device=torch.cuda.get_device_name())
    if not provenance["teacher"].startswith("59c71312"):
        raise ValueError("Unexpected external teacher weight")
    single = current_plan(read_json(args.single))
    device = torch.device("cuda:0")
    args.out.mkdir(parents=True, exist_ok=True)
    if args.phase == "fit":
        calibration = masks["calibration"]
        cases = [args.data / row["relative_path"] for row, keep in zip(local, calibration, strict=True) if keep]
        fit(args, info, table, cases, labels[calibration], single, device, provenance)
    else:
        evaluate(args, rows, local, labels, masks, single, device, provenance)


if __name__ == "__main__":
    main()
