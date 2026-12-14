import argparse
import hashlib
import json
from pathlib import Path

from safetensors.torch import load_file
import timm
import torch


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    source = json.loads((args.model_dir / "source.json").read_bytes())
    config = json.loads((args.model_dir / "config.json").read_bytes())
    weight = args.model_dir / "model.safetensors"
    if digest(weight) != source["weights_sha256"]:
        raise ValueError("The model weight differs from the pinned source")
    timm.layers.set_fused_attn(False)
    model = timm.create_model(config["architecture"], pretrained=False, num_classes=1000).eval()
    model.load_state_dict(load_file(weight), strict=True)
    model.requires_grad_(False)
    defaults = config["pretrained_cfg"]
    shape = defaults.get("test_input_size", defaults["input_size"])
    transform = {key: defaults[key] for key in ("mean", "std", "crop_pct", "interpolation")}
    if "test_crop_pct" in defaults:
        transform["crop_pct"] = defaults["test_crop_pct"]
    with torch.no_grad():
        generator = torch.Generator().manual_seed(93)
        probe = torch.randn(2, *shape, generator=generator)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], with_flops=True) as report:
            model(probe[:1])
        macs = sum(int(entry.flops or 0) for entry in report.key_averages()) // 2
        exported = torch.jit.trace(model, probe[:1], check_trace=False)
        torch.testing.assert_close(exported(probe), model(probe), atol=1e-5, rtol=1e-5)
    path = args.model_dir / "global-mobile.pt"
    exported.save(str(path))
    metrics = {**source, **transform, "input_size": shape, "timm": timm.__version__,
               "profiled_multiply_accumulate": macs, "parameters": sum(p.numel() for p in model.parameters()),
               "export_sha256": digest(path)}
    (args.model_dir / "export.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(metrics, flush=True)


if __name__ == "__main__":
    main()
