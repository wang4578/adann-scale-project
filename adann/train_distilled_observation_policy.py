import argparse
from pathlib import Path
import warnings

import numpy as np
import torch
from torch import nn

from collect_external_teacher import path_hash
from distill_architecture_readout import dump_results, load_comparisons
from evaluate_adaptive_readouts import read_json, score, split_masks, write_json
from evaluate_full_second96 import load_index
from evaluate_learned_scale import build_batches, sha256
from evaluate_rgb_scale import MODEL_CONFIG
from evaluate_tight_views import previous_scheme
from evaluate_view_fusion import current_plan, decide, validate_cache
from models.dynamic_deitS import dynamic_deitS
from train_merged_distillation import distill, teacher_logits
from train_native_recurrent_architecture import data_effects, infer


class PositionCorrection(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.state_projection = nn.Linear(channels, 32, bias=False)
        self.update = nn.Sequential(nn.Linear(70, 48), nn.GELU(), nn.Linear(48, 2))
        nn.init.zeros_(self.update[-1].weight)
        nn.init.zeros_(self.update[-1].bias)

    def forward(self, state, proposal, visited, step):
        side = state.shape[-1]
        axis = torch.linspace(0, 1, side, device=state.device)
        cells = torch.stack(torch.meshgrid(axis, axis, indexing="ij"), -1).reshape(-1, 2)
        relative = cells[None] - (proposal[:, None] * (176 / 288) + (56 / 288))
        local_attention = (-relative.square().sum(-1) / 0.09).softmax(1)
        projection = self.state_projection(state.flatten(2).transpose(1, 2))
        near = (projection * local_attention.unsqueeze(-1)).sum(1)
        before = torch.stack(visited, 1)
        closest = (proposal[:, None] - before).square().sum(-1).min(1).values.sqrt()
        progress = proposal.new_full((len(proposal), 1), step / 3)
        inputs = torch.cat((near, projection.mean(1), proposal, before.mean(1), closest[:, None], progress), 1)
        return self.update(inputs).tanh()


class CorrectedPolicy(dynamic_deitS):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.position_strength = 0.0
        self.actor_state = None
        self.position_corrector = None
        self.policy_net_patch.register_forward_pre_hook(self.remember_actor_input)

    def remember_actor_input(self, layer, inputs):
        self.actor_state = inputs[0].detach()

    def forward_backbone(self, imgs, seq_l=4, ppo_std_this_iter=None):
        self.applied = []
        self.proposals = []
        result = super().forward_backbone(imgs, seq_l=seq_l, ppo_std_this_iter=ppo_std_this_iter)
        result["actions"] = self.applied
        result["proposals"] = self.proposals
        return result

    def get_img_patches(self, input_frames, actions, patch_size, image_size):
        step = len(self.applied)
        initial = actions[:, :2]
        self.proposals.append(initial.detach())
        if step >= 2 and self.position_strength and self.position_corrector is not None:
            with torch.autocast(device_type=actions.device.type, enabled=False):
                offset = self.position_corrector(self.actor_state.float(), initial.float(),
                                                 [position.float() for position in self.applied], step)
                center = (initial.float() + 0.14 * self.position_strength * offset).clamp(0, 1).to(actions.dtype)
            actions = torch.cat((center, actions[:, 2:]), dim=1)
        self.applied.append(actions[:, :2].detach())
        return super().get_img_patches(input_frames, actions, patch_size, image_size)


def create(args, device):
    model = CorrectedPolicy(**MODEL_CONFIG).eval()
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True)["model"], strict=True)
    model.requires_grad_(False).to(device)
    model.position_corrector = PositionCorrection(model.feature_in_chans).to(device)
    return model


def augmented_target(args, ids, rows, labels, masks, single, teacher, configs, provenance):
    paths, labels, baseline, outputs, extra = data_effects(args, rows, ids, labels, masks, single, teacher,
                                                           args.caches, configs, provenance)
    soft = teacher_logits(outputs, teacher).log_softmax(1)
    if args.external:
        record = read_json(args.external / "fit-targets.json")
        archive = args.external / "fit-targets.npz"
        if (record["partition"] != "fit_only" or record["order_sha256"] != path_hash(paths)
                or sha256(archive) != record["target_sha256"]):
            raise ValueError("External scores use a different fitting split")
        with np.load(archive, allow_pickle=False) as data:
            np.testing.assert_array_equal(data["labels"], labels.numpy())
            independent = torch.from_numpy(data["scores"]).float().log_softmax(1)
        soft = torch.logaddexp(soft + np.log(0.55), independent + np.log(0.45))
        extra["external_teacher"] = record
    return paths, labels, baseline, soft, extra


def train(args, ids, rows, labels, masks, single, teacher, configs, provenance, device):
    output = args.out / "policy-frozen.pt"
    if output.is_file():
        raise FileExistsError(output)
    paths, truth, baseline, teacher_scores, external = augmented_target(
        args, ids, rows, labels, masks, single, teacher, configs, provenance)
    cal = masks["calibration"]
    calibration = [args.data / row["relative_path"] for row, keep in zip(rows, cal, strict=True) if keep]
    torch.manual_seed(37)
    model = create(args, device)
    params = list(model.position_corrector.parameters())
    optimizer = torch.optim.AdamW(params, lr=0.00045, weight_decay=0.03)
    scaler = torch.amp.GradScaler("cuda", init_scale=96)
    history = [{"epoch": 0, "strength": 0.0, "calibration": score(infer(model, calibration, single, device), labels[cal])}]
    print("POLICY_FIT", history[-1], flush=True)
    winner = None
    for epoch in range(1, args.epochs + 1):
        model.position_strength = 1.0
        order = torch.randperm(len(paths))
        for block, chunk in enumerate(order.split(args.batch_size * 6), start=1):
            for idx, images in build_batches([paths[i] for i in chunk.tolist()], args.batch_size):
                elements = chunk[idx]
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type):
                    raw = model(images.to(device), seq_l=4)
                heads = torch.stack([*raw["x_glance"], *raw["x_focus"], raw["outputs_reg_focus_net"]], 1).float()
                logits = decide(heads, single).clamp_min(1e-12).log()
                loss = distill(logits, teacher_scores[elements].to(device), baseline[elements].to(device),
                               truth[elements].to(device))
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(optimizer)
                scaler.update()
            if block % 10 == 0 or block == 1:
                print("POLICY_TRAIN", epoch, min(block*args.batch_size*6, len(paths)), len(paths), loss.item(), flush=True)
        for strength in (0.45, 0.8, 1.0):
            model.position_strength = strength
            metrics = score(infer(model, calibration, single, device), labels[cal])
            trial = {"epoch": epoch, "strength": strength, "calibration": metrics}
            history.append(trial)
            print("POLICY_FIT", trial, flush=True)
            if winner is None or quality(trial) > quality(winner):
                winner = {**trial, "weights": {k: v.cpu().clone() for k, v in
                                               model.position_corrector.state_dict().items()}}
    if winner is None:
        raise ValueError("No trained policy candidate")
    torch.save({"winner": winner, "provenance": provenance}, output)
    selected = {k: v for k, v in winner.items() if k != "weights"}
    write_json(args.out / "policy-fit.json", {"winner": selected, "trials": history, "external": external,
                                             "provenance": provenance, "trainable_parameters": sum(p.numel() for p in params)})
    print("POLICY_LOCK", selected, flush=True)


def quality(trial):
    return trial["calibration"]["hits1"], trial["calibration"]["hits5"], -trial["strength"], -trial["epoch"]


def evaluate(args, ids, rows, labels, masks, single, provenance, device):
    source = args.out / "policy-frozen.pt"
    frozen = torch.load(source, map_location="cpu", weights_only=True)
    if frozen["provenance"] != provenance:
        raise ValueError("A different setup was used during training")
    model = create(args, device)
    model.position_corrector.load_state_dict(frozen["winner"]["weights"], strict=True)
    model.position_strength = frozen["winner"]["strength"]
    forecasts = []
    changes = []
    with torch.inference_mode():
        for start in range(0, len(rows), 1024):
            stop = min(start + 1024, len(rows))
            output = args.out / f"policy-{start // 1024:03d}.npz"
            if not output.is_file():
                predicted, moved = [], []
                for _, images in build_batches([args.data / row["relative_path"] for row in rows[start:stop]], 64):
                    with torch.autocast(device_type=device.type):
                        raw = model(images.to(device), seq_l=4)
                    head = torch.stack([*raw["x_glance"], *raw["x_focus"], raw["outputs_reg_focus_net"]], 1).float()
                    predicted.append(decide(head, single).topk(5, 1).indices.to(torch.int16).cpu().numpy())
                    shifted = torch.stack(raw["actions"], 1).float() - torch.stack(raw["proposals"], 1).float()
                    moved.append((shifted.norm(dim=2) * 176).cpu().numpy())
                with output.with_suffix(".partial").open("wb") as stream:
                    np.savez(stream, ids=ids[start:stop], predicted=np.concatenate(predicted), shifts=np.concatenate(moved))
                output.with_suffix(".partial").replace(output)
            with np.load(output, allow_pickle=False) as data:
                np.testing.assert_array_equal(ids[start:stop], data["ids"])
                forecasts.append(data["predicted"])
                changes.append(data["shifts"])
            print(f"POLICY_FULL {stop}/{len(rows)}", flush=True)
    ranks = load_comparisons(args.comparisons, rows)
    ranks["distilled_actor"] = np.concatenate(forecasts)
    moved = np.concatenate(changes)
    if np.count_nonzero(moved[:, :2]):
        raise ValueError("The refinement must begin at the third observation")
    budgets = {name: {"full_forwards": 4 if name == "teacher" else 1, "local_observations": 16 if name == "teacher" else 4}
               for name in ranks}
    budgets["distilled_actor"]["mean_offset_in_source_pixels"] = moved.mean(0).tolist()
    dump_results(args, rows, labels, masks, ranks, budgets, {**provenance, "snapshot_sha256": sha256(source)})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("fit", "evaluate"), required=True)
    for key in ("data", "extra", "checkpoint", "single", "teacher", "comparisons", "out", "manifest", "external"):
        parser.add_argument(f"--{key}", type=Path, required=key not in ("manifest", "external"))
    parser.add_argument("--caches", type=Path, nargs=4, required=True)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=20)
    args = parser.parse_args()
    warnings.filterwarnings("ignore", message="Default grid_sample")
    torch.set_num_threads(4)
    index, seen = args.data / "validation-index.jsonl", args.data / "full_seen.txt"
    rows = load_index(index)
    ids = np.array([row["validation_id"] for row in rows], dtype=np.int32)
    labels = np.array([row["class_index"] for row in rows], dtype=np.int64)
    masks = split_masks(rows, seen)
    configs = [validate_cache(path, index, bool(i % 2), len(rows)) for i, path in enumerate(args.caches)]
    single, teacher = current_plan(read_json(args.single)), previous_scheme(args.teacher)
    provenance = {name + "_sha256": sha256(getattr(args, name)) for name in ("checkpoint", "single", "teacher", "comparisons")}
    provenance.update(index_sha256=sha256(index), seen_sha256=sha256(seen), code_sha256=sha256(Path(__file__)),
                      extra_sha256=sha256(args.extra / "training-config.json"), caches=configs, epochs=args.epochs,
                      batch_size=args.batch_size)
    if args.external:
        provenance["external"] = sha256(args.external / "fit-targets.json")
    device = torch.device("cuda:0")
    args.out.mkdir(parents=True, exist_ok=True)
    if args.phase == "fit":
        train(args, ids, rows, labels, masks, single, teacher, configs, provenance, device)
    else:
        evaluate(args, ids, rows, labels, masks, single, provenance, device)


if __name__ == "__main__":
    main()
