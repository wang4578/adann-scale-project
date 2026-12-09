import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import warnings

import numpy as np
from PIL import Image
import torch
from torchvision import transforms

from collect_architecture_trace import score_heads
from distill_architecture_readout import dump_results
from evaluate_adaptive_readouts import fit_recipes, fuse, read_json, score, split_masks, write_json
from evaluate_full_second96 import load_index
from evaluate_learned_scale import sha256
from evaluate_rgb_scale import MODEL_CONFIG, forward
from train_native_recurrent_architecture import RecurrentDeiTS, RecurrentUpdate
from verify_architecture_tables import read
from verify_view_results import ranked


class MobileGlobalDeiTS(RecurrentDeiTS):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.global_model = None
        self.full_input = None
        self.fixed_scores = None
        self.global_calls = 0

    def infer_focus_net_only(self, imgs):
        if self.fixed_scores is not None:
            return self.fixed_scores
        self.global_calls += 1
        return self.global_model(self.full_input)

    def observed(self, local, whole, device, strength, fixed_scores=None):
        self.global_calls = 0
        self.full_input = whole
        self.strength = strength
        self.fixed_scores = fixed_scores
        result = forward(self, local, 4, device)
        if len(result["actions"]) != 4 or self.global_calls != int(fixed_scores is None):
            raise ValueError("Unexpected number of local or global forward calls")
        self.full_input = self.fixed_scores = None
        return score_heads(result)


def create_model(args, device):
    net = MobileGlobalDeiTS(**MODEL_CONFIG).eval()
    net.load_state_dict(torch.load(args.checkpoint, weights_only=True, map_location="cpu")["model"], strict=True)
    net.global_model = torch.jit.load(str(args.mobile / "global-mobile.pt"), map_location="cpu").eval()
    winner = torch.load(args.recurrent, weights_only=True, map_location="cpu")["winner"]
    net.readout_update = RecurrentUpdate(net.feature_in_chans)
    net.readout_update.load_state_dict({key: torch.as_tensor(value) for key, value in winner["state"].items()})
    return net.requires_grad_(False).to(device), winner["strength"]


def original_global_macs():
    tokens = (160 // 16) ** 2
    channels = MODEL_CONFIG["feature_in_chans"]
    blocks = MODEL_CONFIG["focus_net_depth"]
    patch_projection = tokens * channels * 3 * 16 ** 2
    attention = 2 * channels * tokens ** 2
    projected = (4 + 2 * MODEL_CONFIG["focus_net_mlp_ratio"]) * tokens * channels ** 2
    return patch_projection + blocks * (attention + projected) + channels * 1000


def preprocess(shape, resize, interpolation, mean, std):
    return transforms.Compose([transforms.Resize(resize, interpolation=interpolation), transforms.CenterCrop(shape),
                               transforms.ToTensor(), transforms.Normalize(mean, std)])


def input_transforms(mobile, field="matched"):
    bicubic = transforms.InterpolationMode.BICUBIC
    mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
    standard = preprocess(288, 311, bicubic, mean, std)
    size = mobile["input_size"][-1]
    global_resize = round(size * 311 / 288) if field == "matched" else int(size / mobile["crop_pct"])
    global_view = preprocess(size, global_resize,
                             transforms.InterpolationMode(mobile["interpolation"]), mobile["mean"], mobile["std"])
    return standard, global_view


def paired_images(paths, transforms_pair):
    local, whole = [], []
    for name in paths:
        with Image.open(name) as source:
            rgb = source.convert("RGB")
            local.append(transforms_pair[0](rgb))
            whole.append(transforms_pair[1](rgb))
    return torch.stack(local), torch.stack(whole)


def paired_batches(paths, transforms_pair, width, device):
    slices = iter(paths[start:start + width] for start in range(0, len(paths), width))
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(paired_images, next(slices), transforms_pair)
        for following in slices:
            local, whole = pending.result()
            pending = pool.submit(paired_images, following, transforms_pair)
            yield local.to(device), whole.to(device)
        local, whole = pending.result()
        yield local.to(device), whole.to(device)


def evidence(args, index, ids, masks, model, strength, device, transform, provenance):
    path = args.out / "fit-evidence.npz"
    record = args.out / "fit-evidence-config.json"
    selection = masks["previously_used"]
    used = [args.data / row["relative_path"] for row, keep in zip(index, selection, strict=True) if keep]
    if not path.is_file():
        chunks = []
        with torch.inference_mode():
            for pair in paired_batches(used, transform, args.batch_size, device):
                plain = model.observed(*pair, device, 0.0)
                recurrent = model.observed(*pair, device, strength, fixed_scores=plain[:, 5])
                if not torch.equal(plain[:, 5], recurrent[:, 5]):
                    raise ValueError("Fitting comparison must share identical global logits")
                chunks.append(torch.stack((plain, recurrent), 1).half().cpu().numpy())
                if len(chunks) % 16 == 0:
                    print(f"MOBILE_DEVELOPMENT {min(len(chunks)*args.batch_size,len(used))}/{len(used)}", flush=True)
        write_json(record, provenance)
        with path.with_suffix(".partial").open("wb") as stream:
            np.savez(stream, ids=ids[selection], evidence=np.concatenate(chunks))
        path.with_suffix(".partial").replace(path)
    if read_json(record) != provenance:
        raise ValueError("Cached development scores use a different model, index or protocol")
    with np.load(path, allow_pickle=False) as local:
        np.testing.assert_array_equal(local["ids"], ids[selection])
        return torch.from_numpy(local["evidence"]).float()


def accuracy(values, labels):
    return score(values.topk(5, 1).indices.numpy(), labels)


def fit(args, index, ids, labels, masks, net, strength, device, transform, provenance):
    frozen = args.out / "mobile-frozen.json"
    if frozen.is_file():
        raise FileExistsError(frozen)
    pair = evidence(args, index, ids, masks, net, strength, device, transform, provenance)
    eligible = masks["previously_used"]
    train, calibration = masks["fit"][eligible], masks["calibration"][eligible]
    answer = torch.as_tensor(labels[eligible][train])
    validation = labels[eligible][calibration]
    trials = []
    controls = []
    names = ("original_updates", "gated_updates")
    global_fit = accuracy(pair[train, 0, 5], answer.numpy())
    global_cal = accuracy(pair[calibration, 0, 5], validation)
    if global_fit["top1"] < 65.0:
        raise ValueError("Mobile model ImageNet label order or input transform failed validation")
    for code, family in enumerate(names):
        combined = pair[:, code]
        for heads in ([0, 1, 2, 3, 4], [0, 1, 2, 3, 4, 5], [2, 3, 4, 5]):
            options = fit_recipes(combined[train][:, heads], answer, heads, 4)
            for recipe, parameters in options.items():
                plan = {"heads": heads, "budget": 4, "recipe": recipe, "parameters": parameters}
                report = accuracy(fuse(combined[calibration], plan), validation)
                entry = {"family": family, "plan": plan, "calibration": report}
                (trials if 5 in heads else controls).append(entry)
                print("MOBILE_FIT", family, heads, recipe, report, flush=True)
    winner = max(trials, key=quality)
    control = max((trial for trial in controls if trial["family"] == winner["family"]), key=quality)
    write_json(frozen, {"provenance": provenance, "winner": winner, "local_control": control,
                       "trials": trials, "controls": controls, "global_fit": global_fit, "global_calibration": global_cal})
    print("MOBILE_LOCK", winner["family"], winner["plan"]["recipe"], winner["plan"]["heads"],
          winner["calibration"], "global", global_cal, flush=True)


def quality(entry):
    report = entry["calibration"]
    return report["hits1"], report["hits5"], -int(entry["family"] == "gated_updates"), -len(entry["plan"]["heads"])


def evaluate(args, index, rows, ids, labels, masks, net, strength, device, transform, provenance, mobile):
    frozen = args.out / "mobile-frozen.json"
    saved = read_json(frozen)
    if saved["provenance"] != provenance:
        raise ValueError("The evaluation inputs differ from the locked training protocol")
    baseline = read(args.hardware / "predictions.csv.gz")
    if any(file["filename"] != row["filename"] for file, row in zip(baseline, rows, strict=True)):
        raise ValueError("The baseline has a different image order")
    winner, control = saved["winner"], saved["local_control"]
    chosen_strength = strength if winner["family"] == "gated_updates" else 0.0
    chunks = []
    with torch.inference_mode():
        for start in range(0, len(rows), 1024):
            stop = min(start + 1024, len(rows))
            path = args.out / f"mobile-{start//1024:03d}.npz"
            if not path.is_file():
                results = []
                inputs = [args.data / row["relative_path"] for row in index[start:stop]]
                for local, whole in paired_batches(inputs, transform, args.batch_size, device):
                    scores = net.observed(local, whole, device, chosen_strength).float()
                    values = (scores[:, 5], fuse(scores, control["plan"]), fuse(scores, winner["plan"]))
                    results.append(torch.stack([v.topk(5, 1).indices for v in values], 1).to(torch.int16).cpu().numpy())
                with path.with_suffix(".partial").open("wb") as stream:
                    np.savez(stream, ids=ids[start:stop], results=np.concatenate(results))
                path.with_suffix(".partial").replace(path)
            with np.load(path, allow_pickle=False) as data:
                np.testing.assert_array_equal(ids[start:stop], data["ids"])
                chunks.append(data["results"])
            print(f"MOBILE_FULL {stop}/{len(rows)}", flush=True)
    array = np.concatenate(chunks)
    ranks = {name: ranked(baseline, name) for name in ("original", "baseline", "recurrent_joint")}
    for i, name in enumerate(("mobile_alone", "local_alone", "mobile_global_adann")):
        ranks[name] = array[:, i]
    budgets = {name: {"full_forwards": 1, "local_observations": 4} for name in ranks}
    budgets["mobile_alone"]["local_observations"] = 0
    budgets["mobile_global_adann"].update(original_global_calls=0, new_global_calls=1,
                                          new_global_parameters=mobile["parameters"],
                                          global_macs_estimate=mobile["profiled_multiply_accumulate"],
                                          original_global_macs_estimate=original_global_macs())
    dump_results(args, rows, labels, masks, ranks, budgets,
                 {**provenance, "snapshot_sha256": sha256(frozen),
                  "hardware_reference_sha256": sha256(args.hardware / "predictions.csv.gz")})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("fit", "evaluate"), required=True)
    for name in ("data", "index", "seen", "checkpoint", "recurrent", "mobile", "hardware", "manifest", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--field", choices=("matched", "native"), default="matched")
    args = parser.parse_args()
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", message="Default grid_sample")
    torch.set_num_threads(4)
    rows = load_index(args.index)
    index = load_index(args.data / "validation-index.jsonl")
    if any((a["filename"], a["class_index"]) != (b["filename"], b["class_index"])
           for a, b in zip(rows, index, strict=True)):
        raise ValueError("The local ImageNet annotation index differs from the paired split")
    ids = np.asarray([row["validation_id"] for row in rows], dtype=np.int32)
    labels = np.asarray([row["class_index"] for row in rows], dtype=np.int64)
    masks = split_masks(rows, args.seen)
    mobile = read_json(args.mobile / "export.json")
    if (mobile["export_sha256"] != sha256(args.mobile / "global-mobile.pt")
            or not 0 < mobile["profiled_multiply_accumulate"] <= original_global_macs()):
        raise ValueError("The global branch export must match its manifest and multiply-accumulate budget")
    provenance = {key: sha256(getattr(args, key)) for key in ("index", "seen", "checkpoint", "recurrent", "manifest")}
    provenance.update(mobile=sha256(args.mobile / "export.json"), code=sha256(Path(__file__)), device=torch.cuda.get_device_name(),
                      torch=str(torch.__version__), batch_size=args.batch_size, field=args.field)
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    model, strength = create_model(args, device)
    pair = input_transforms(mobile, args.field)
    if args.phase == "fit":
        fit(args, index, ids, labels, masks, model, strength, device, pair, provenance)
    else:
        evaluate(args, index, rows, ids, labels, masks, model, strength, device, pair, provenance, mobile)


if __name__ == "__main__":
    main()
