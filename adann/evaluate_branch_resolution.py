import argparse
from pathlib import Path
import warnings

import numpy as np
import torch

from distill_architecture_readout import dump_results, load_comparisons
from evaluate_adaptive_readouts import read_json, read_shards, score, split_masks, write_json
from evaluate_full_second96 import load_index
from evaluate_learned_scale import build_batches, sha256
from evaluate_rgb_scale import MODEL_CONFIG
from evaluate_view_fusion import current_plan, decide
from models.dynamic_deitS import dynamic_deitS


RESOLUTIONS = (128, 144, 160, 176, 192, 224)
PAIRS = ((128, 176), (128, 192), (128, 224), (144, 176), (144, 192))


def token_cost(side):
    tokens = (side // 16) ** 2
    return 12 * 384 ** 2 * tokens + 2 * 384 * tokens ** 2


def routing_input(heads):
    p = heads[:, :5].float().softmax(2)
    values, labels = p.topk(2, dim=2)
    entropy = -(p * p.clamp_min(1e-12).log()).sum(2)
    aligned = (labels[:, :, 0] == labels[:, -1:, 0]).float()
    return torch.cat((values[:, :, 0], values[:, :, 0] - values[:, :, 1], entropy, aligned), 1)


def allocation(features, plan):
    if plan["method"] == "fixed":
        return torch.full((len(features),), plan["side"], dtype=torch.long, device=features.device)
    low, high = plan["pair"]
    fraction = (token_cost(160) - token_cost(low)) / (token_cost(high) - token_cost(low))
    number = min(len(features), int(len(features) * fraction))
    if plan["method"] == "uniform":
        order = torch.arange(len(features), device=features.device) * 104729 % 65521
    else:
        scaled = (features - features.new_tensor(plan["mean"])) / features.new_tensor(plan["std"])
        order = scaled @ features.new_tensor(plan["weights"])
    picked = order.topk(number).indices
    resolution = torch.full((len(features),), low, dtype=torch.long, device=features.device)
    resolution[picked] = high
    return resolution


class DeferredGlobalDeiTS(dynamic_deitS):
    def __init__(self, **configuration):
        super().__init__(**configuration)
        self.resolution_plan = None

    def infer_focus_net_only(self, images):
        if self.resolution_plan is None:
            return super().infer_focus_net_only(images)
        return None

    def forward_backbone(self, imgs, seq_l=4, ppo_std_this_iter=None):
        result = super().forward_backbone(imgs, seq_l=seq_l, ppo_std_this_iter=ppo_std_this_iter)
        if self.resolution_plan is None:
            return result
        heads = torch.stack([*result["x_glance"], *result["x_focus"]], 1)
        chosen = allocation(routing_input(heads), self.resolution_plan)
        posterior = heads.new_empty((len(imgs), heads.shape[-1]))
        for side in sorted(set(chosen.tolist())):
            keep = chosen == side
            values = self.focus_net(imgs[keep], infer_focus_net_only=side)
            posterior[keep] = values.to(posterior.dtype)
        result["outputs_reg_focus_net"] = posterior
        result["resolution"] = chosen
        return result


def build_model(args, device):
    model = DeferredGlobalDeiTS(**MODEL_CONFIG).eval().to(device)
    model.load_state_dict(torch.load(args.checkpoint, weights_only=True, map_location="cpu")["model"], strict=True)
    model.requires_grad_(False)
    return model


def collect(args, rows, ids, labels, masks, single, device, provenance):
    target = args.out / "branch-development.npz"
    if target.exists():
        raise FileExistsError("The branch-resolution development trace already exists")
    use = masks["previously_used"]
    model = build_model(args, device)
    store, truths, ranking = [], [], []
    raw_cache = Path(args.original)
    config = read_json(raw_cache / "config.json")
    for section, heads, _ in read_shards(raw_cache, ids, config["shard_size"]):
        selected = [row for row, keep in zip(rows[section], use[section], strict=True) if keep]
        if not selected:
            continue
        raw = torch.from_numpy(heads[use[section]])
        truth = torch.from_numpy(labels[section][use[section]])
        store.append(routing_input(raw).numpy())
        probabilities, ranks = [], []
        with torch.inference_mode(), torch.autocast(device_type=device.type, enabled=True):
            for positions, images in build_batches([args.data / row["relative_path"] for row in selected], 64):
                views = []
                for side in RESOLUTIONS:
                    predicted = model.focus_net(images.to(device), infer_focus_net_only=side).float().cpu()
                    values = decide(torch.cat((raw[positions, :5], predicted[:, None]), 1), single)
                    views.append((values.gather(1, truth[positions, None]).clamp_min(1e-12).log().squeeze(1).numpy(),
                                  values.topk(5, 1).indices.numpy()))
                probabilities.append(np.stack([item[0] for item in views], 1))
                ranks.append(np.stack([item[1] for item in views], 1))
        truths.extend(probabilities)
        ranking.extend(ranks)
        print(f"RESOLUTION_DEV {section.stop}/{len(rows)}", flush=True)
    with target.open("wb") as stream:
        np.savez(stream, ids=ids[use], features=np.concatenate(store), logprob=np.concatenate(truths),
                 ranking=np.concatenate(ranking))
    write_json(args.out / "development-config.json", provenance)


def fit(args, ids, labels, masks, provenance):
    if read_json(args.out / "development-config.json") != provenance:
        raise ValueError("Resolution fitting inputs have changed")
    source = args.out / "branch-development.npz"
    with np.load(source, allow_pickle=False) as evidence:
        use = masks["previously_used"]
        np.testing.assert_array_equal(evidence["ids"], ids[use])
        features, logp, ranking = torch.from_numpy(evidence["features"]), evidence["logprob"], evidence["ranking"]
    target = labels[use]
    train, calibration = masks["fit"][use], masks["calibration"][use]
    mean = features[train].mean(0)
    std = features[train].std(0).clamp_min(0.03)
    train_x = (features[train] - mean) / std
    options = {"fixed": [], "budgeted": []}
    for side in RESOLUTIONS:
        location = RESOLUTIONS.index(side)
        options["fixed"].append({"method": "fixed", "side": side,
                                 "calibration": score(ranking[calibration, location], target[calibration])})
    for low, high in PAIRS:
        left, right = RESOLUTIONS.index(low), RESOLUTIONS.index(high)
        won = (ranking[..., 0] == target[:, None]).astype(np.float32)
        for mode in ("uniform", "loss", "correct"):
            if mode == "loss":
                observed = (logp[train, right] - logp[train, left]).clip(-1, 1)
            else:
                observed = won[train, right] - won[train, left]
            penalty = torch.eye(train_x.shape[1]) * (0.08 * len(train_x))
            rhs = torch.from_numpy(observed - observed.mean())
            weights = torch.linalg.solve(train_x.T @ train_x + penalty, train_x.T @ rhs)
            plan = {"method": mode, "pair": [low, high], "mean": mean.tolist(), "std": std.tolist(),
                    "weights": weights.tolist()}
            selected = torch.cat([allocation(part, plan) for part in features[calibration].split(64)]).numpy()
            index = np.where(selected == high, right, left)
            plan["calibration"] = score(ranking[calibration][np.arange(len(index)), index], target[calibration])
            plan["calibration_cost_ratio"] = float(np.mean([token_cost(int(side)) for side in selected]) / token_cost(160))
            options["budgeted"].append(plan)
    choices = {"fixed_branch": max(options["fixed"], key=lambda plan: plan["calibration"]["hits1"]),
               "matched_compute_router": max((plan for plan in options["budgeted"] if plan["method"] != "uniform"),
                                            key=lambda plan: plan["calibration"]["hits1"])}
    write_json(args.out / "resolution-frozen.json", {"provenance": provenance, "options": options, "choices": choices})
    print("RESOLUTION_LOCK", choices, flush=True)


def evaluate(args, rows, ids, labels, masks, single, device, provenance):
    filename = args.out / "resolution-frozen.json"
    locked = read_json(filename)
    if locked["provenance"] != provenance:
        raise ValueError("The resolution comparison differs from the frozen selection")
    raw_cache = Path(args.original)
    config = read_json(raw_cache / "config.json")
    reference = load_comparisons(args.comparisons, rows)
    plans = locked["choices"]
    result, cost = {}, {}
    model = build_model(args, device)
    for section, readouts, _ in read_shards(raw_cache, ids, config["shard_size"]):
        path = args.out / f"resolution-{section.start//config['shard_size']:03d}.npz"
        chosen = rows[section]
        if not path.exists():
            output = {name: [] for name in plans}
            distributions = {name: [] for name in plans}
            with torch.inference_mode(), torch.autocast(device_type=device.type, enabled=True):
                for positions, images in build_batches([args.data / row["relative_path"] for row in chosen], 64):
                    raw = torch.from_numpy(readouts[positions]).to(device)
                    x = images.to(device)
                    features = routing_input(raw)
                    for name, plan in plans.items():
                        sides = allocation(features, plan)
                        posterior = raw[:, 5].clone()
                        for side in sorted(set(sides.tolist())):
                            if side == 160:
                                continue
                            keep = sides == side
                            posterior[keep] = model.focus_net(x[keep], infer_focus_net_only=side).float()
                        after = decide(torch.cat((raw[:, :5], posterior[:, None]), 1), single)
                        output[name].append(after.topk(5, 1).indices.cpu().numpy().astype(np.int16))
                        distributions[name].append(sides.cpu().numpy().astype(np.int16))
            staged = path.with_suffix(".staged")
            with staged.open("wb") as stream:
                np.savez(stream, ids=ids[section], **{name: np.concatenate(values) for name, values in output.items()},
                         **{f"side_{name}": np.concatenate(values) for name, values in distributions.items()})
            staged.replace(path)
        with np.load(path, allow_pickle=False) as evidence:
            np.testing.assert_array_equal(evidence["ids"], ids[section])
            for name in plans:
                result.setdefault(name, []).append(evidence[name])
                cost.setdefault(name, []).append(evidence[f"side_{name}"])
        print(f"RESOLUTION_EVAL {section.stop}/{len(rows)}", flush=True)
    reference.update({name: np.concatenate(chunks) for name, chunks in result.items()})
    budgets = {name: {"full_forwards": 4 if name == "teacher" else 1, "local_observations": 16 if name == "teacher" else 4}
               for name in reference}
    for name, chunks in cost.items():
        sizes = np.concatenate(chunks)
        unique, counts = np.unique(sizes, return_counts=True)
        budgets[name]["global_resolution_counts"] = dict(zip(map(str, unique), map(int, counts), strict=True))
        budgets[name]["global_macs_ratio"] = float(sum(token_cost(int(side)) * int(count) for side, count in zip(unique, counts))
                                                    / (len(sizes) * token_cost(160)))
    dump_results(args, rows, labels, masks, reference, budgets, {**provenance, "snapshot_sha256": sha256(filename)})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("collect", "fit", "evaluate"), required=True)
    for field in ("data", "original", "checkpoint", "single", "comparisons", "out"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    args = parser.parse_args()
    warnings.filterwarnings("ignore", category=FutureWarning)
    torch.set_num_threads(4)
    index, seen = args.data / "validation-index.jsonl", args.data / "full_seen.txt"
    rows = load_index(index)
    ids = np.asarray([row["validation_id"] for row in rows], dtype=np.int32)
    labels = np.asarray([row["class_index"] for row in rows], dtype=np.int64)
    masks = split_masks(rows, seen)
    single = current_plan(read_json(args.single))
    cache_config = read_json(args.original / "config.json")
    if cache_config["dataset_index_sha256"] != sha256(index) or cache_config["checkpoint_sha256"] != sha256(args.checkpoint):
        raise ValueError("The fixed local predictions use different model inputs")
    provenance = {"cache": cache_config, "seen_sha256": sha256(seen), "code_sha256": sha256(Path(__file__)),
                  "single_sha256": sha256(args.single), "comparisons_sha256": sha256(args.comparisons)}
    device = torch.device("cuda:0")
    args.out.mkdir(parents=True, exist_ok=True)
    if args.phase == "collect":
        collect(args, rows, ids, labels, masks, single, device, provenance)
    elif args.phase == "fit":
        fit(args, ids, labels, masks, provenance)
    else:
        evaluate(args, rows, ids, labels, masks, single, device, provenance)


if __name__ == "__main__":
    main()
