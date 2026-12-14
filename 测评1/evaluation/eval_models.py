"""Load AdaptiveNN inference without changing the original project checkout."""

from __future__ import annotations

import hashlib
from importlib import import_module
import json
from pathlib import Path
import sys
from types import SimpleNamespace

from PIL import Image
import torch
from torchvision import transforms

from eval_metrics import STAGES

MODEL_CONFIG = {
    "seq_len": 4,
    "feature_in_chans": 384,
    "recover_n": 5,
    "remaining_blocks": 4,
    "glance_input_size": 112,
    "glance_net_depth": 12,
    "glance_net_mlp_ratio": 4,
    "glance_net_drop_path": 0.1,
    "focus_patch_size": 112,
    "focus_net_reg_size": 160,
    "focus_net_depth": 12,
    "focus_net_mlp_ratio": 4,
    "focus_net_drop_path": 0.1,
    "multi_cls_drop_path": 0.1,
    "policy_net_hidden_chans": 128,
    "policy_net_kernel_size": 3,
    "num_classes": 1000,
}
class EvaluationModels:
    def __init__(self, input_transforms, device, predict):
        self.input_transforms = input_transforms
        self.device = device
        self._predict = predict

    def preprocess(self, path: Path) -> tuple[torch.Tensor, ...]:
        with Image.open(path) as image:
            rgb = image.convert("RGB")
            return tuple(transform(rgb) for transform in self.input_transforms)

    def predict(self, images: tuple[torch.Tensor, ...]) -> dict[str, torch.Tensor]:
        if len(images) != len(self.input_transforms):
            raise ValueError(f"Expected {len(self.input_transforms)} batched input tensors.")
        with torch.inference_mode():
            return self._predict(tuple(image.to(self.device) for image in images))


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _check_digest(path: Path, expected: str) -> None:
    if _digest(path) != expected:
        raise ValueError(f"SHA-256 differs from the frozen recipe for {path}.")


def _read_json(path: Path) -> dict:
    return json.loads(path.read_bytes())


def _load_mobile(source: Path, project_work: Path, export: Path, checkpoint: Path, device):
    if export.is_file() and export.name != "global-mobile.pt":
        raise ValueError("Mobile export must be a directory or a file named global-mobile.pt.")
    directory = export.parent if export.is_file() else export
    architecture = project_work / "full-val-architecture-aes"
    frozen = _read_json(architecture / "mobile-global" / "mobile-frozen.json")
    recurrent = architecture / "recurrent" / "recurrent-frozen.pt"
    archived_export = project_work / "mobile-global-model" / "export.json"

    provenance = frozen["provenance"]
    _check_digest(checkpoint, provenance["checkpoint"])
    _check_digest(recurrent, provenance["recurrent"])
    _check_digest(archived_export, provenance["mobile"])
    reference = _read_json(archived_export)
    metadata = _read_json(directory / "export.json")
    for key in ("model", "revision", "weights_sha256", "input_size", "mean", "std", "interpolation", "crop_pct"):
        if metadata[key] != reference[key]:
            raise ValueError(f"Mobile export metadata differs from the frozen model for {key}.")
    _check_digest(directory / "global-mobile.pt", metadata["export_sha256"])

    mobile_api = import_module("evaluate_mobile_global")
    if Path(mobile_api.__file__).parent.resolve() != source:
        raise RuntimeError("Loaded mobile evaluation helpers from a different checkout.")
    model, strength = mobile_api.create_model(
        SimpleNamespace(checkpoint=checkpoint, mobile=directory, recurrent=recurrent), device
    )
    recipe = frozen["winner"]
    if recipe["plan"]["recipe"] not in {"probabilities", "confidence_gate"}:
        raise ValueError("The frozen MobileNetV4 recipe must return class probabilities.")
    strength = strength if recipe["family"] == "gated_updates" else 0.0
    return model, strength, recipe["plan"], mobile_api.input_transforms(metadata, provenance["field"])


def load_models(
    repo: Path,
    checkpoint: Path,
    device: torch.device,
    mobile_export: Path | None = None,
    project_work: Path | None = None,
) -> EvaluationModels:
    """Load official per-stage predictions and available frozen project recipes."""
    repo = repo.resolve()
    source = repo / "adann" if (repo / "adann" / "models" / "dynamic_deitS.py").is_file() else repo
    model_source = source / "models" / "dynamic_deitS.py"
    if not model_source.is_file():
        raise FileNotFoundError(f"Cannot find AdaptiveNN model source at {model_source}.")
    project_source = (source / "evaluate_view_fusion.py").is_file()
    if project_work is None and project_source:
        candidate = source.parent / "experiment-work" / "group12-scale"
        if candidate.is_dir():
            project_work = candidate
    if (project_work is not None or mobile_export is not None) and not project_source:
        raise ValueError("A project fusion recipe requires the group checkout containing adann/.")
    if mobile_export is not None and project_work is None:
        raise ValueError("A MobileNetV4 export requires the group12-scale experiment directory.")

    # The original implementation imports its vendored timm from models/timm.
    sys.path[:0] = [str(source / "models"), str(source)]
    model_api = import_module("models.dynamic_deitS")
    if Path(model_api.__file__).resolve() != model_source:
        raise RuntimeError("Loaded AdaptiveNN from a different checkout in this Python process.")

    official = model_api.dynamic_deitS(**MODEL_CONFIG).eval()
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
    official.load_state_dict(weights["model"], strict=True)
    official.requires_grad_(False).to(device)
    del weights

    input_transforms = (transforms.Compose([
        transforms.Resize(311, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(288),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ]),)
    single_plan = mobile_plan = None
    if project_work is not None:
        archive = _read_json(project_work / "full-val-readout-fusion-aes" / "frozen.json")
        _check_digest(checkpoint, archive["provenance"]["readouts"]["checkpoint_sha256"])
        view_fusion = import_module("evaluate_view_fusion")
        score_heads = import_module("collect_architecture_trace").score_heads
        single_plan = view_fusion.current_plan(archive)
        if single_plan["recipe"] not in {"probabilities", "confidence_gate"}:
            raise ValueError("The frozen single-view recipe must return class probabilities.")
        if mobile_export is not None:
            mobile, strength, mobile_plan, input_transforms = _load_mobile(
                source, project_work, mobile_export, checkpoint, device
            )
            fuse = import_module("evaluate_adaptive_readouts").fuse

    def predict(images):
        local = images[0]
        with torch.autocast("cuda", enabled=device.type == "cuda"):
            output = official(local, seq_l=4)
        stages = (*output["x_glance"], *output["x_focus"])
        result = {
            key: logits.float().softmax(dim=1)
            for key, logits in zip(STAGES, stages, strict=True)
        }
        if single_plan is not None:
            result["single_view"] = view_fusion.decide(score_heads(output), single_plan)
        if mobile_plan is not None:
            result["mobile_fusion"] = fuse(mobile.observed(local, images[1], device, strength), mobile_plan)
        return result

    return EvaluationModels(input_transforms, device, predict)
