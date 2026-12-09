from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
RUN = ROOT / "ucr-aes-2gpu"
EXPECTED = {
    "metrics.json": "96421dc4daf052105591f7b358d3b2920dd837a3d2e33fdd4e47f494c8305229",
    "test_predictions.csv": "5bcb3a5309ff0b986bb0de3624ceba4339fdb0d6b855b6d1db8222c2afc28002",
}
DESCRIPTIONS = {
    "fixed112": "两次都用 112",
    "first80": "第一次缩小到 80，第二次用 112",
    "first160_if_fits": "第一次放大到 160，越界时退回 112",
    "rgb_original": "用局部颜色对比、梯度和匀质性选尺度",
    "learned_rgb_glance": "用 RGB、位置和粗看置信度学习第一次的尺度收益",
    "second80": "第一次用 112，第二次缩小到 80",
    "second160_if_fits": "第一次用 112，第二次尝试 160，越界时退回 112",
    "learned_rgb_after_first": "第一次固定 112，结合第一次分类置信度学习第二次尺度",
    "fixed112_logit_mix": "固定窗口，融合各阶段分类分数",
    "calibrated_scale_logit_mix": "用校准集同时选择尺度日程和分类分数权重",
    "adaptive_stage_logit_mix": "根据置信度、熵和一致性逐图决定融合权重",
    "full_frame160": "取 160×160 全图分支的分类输出",
    "local_global_logit_mix": "融合局部与全图分类分数",
    "selective_second_scale_fusion": "低置信度且替代尺度合法时再次观察并融合",
    "dual_second_scale_fusion": "替代尺度合法时再次观察并融合",
    "learned_fine_second_scale": "用 RGB、位置和置信度在更细的候选范围内选第二次尺度",
}


def describe(method):
    if method.startswith("fine_second"):
        return f"第一次用 112，第二次尝试 {method.removeprefix('fine_second')}"
    return DESCRIPTIONS[method]


def read(name):
    return (RUN / name).read_text(encoding="utf-8")


def verify(metrics):
    for name, expected in EXPECTED.items():
        with (RUN / name).open("rb") as source:
            assert hashlib.file_digest(source, "sha256").hexdigest() == expected
    assert metrics["gpu_devices"] == ["NVIDIA RTX A4500", "NVIDIA RTX A4500"]
    assert metrics["cuda_visible_devices"].split(",") == [
        "GPU-f3bb7da9-035c-6ab8-8233-47621175ef5e", "GPU-6ceec4ee-73cb-a2c7-242b-704838875b15"
    ]
    assert metrics["checkpoint_sha256"] == "b7413f83fb5b99aeba76ff60c66c3049c6c4f4232c6f530e5e414ee214b2a316"
    assert metrics["manifest_sha256"] == "9534066734e21b61a972c5066d7e7ec5522748f783959ba9dcbb1f4c3d8e49c7"
    by_method = defaultdict(dict)
    with (RUN / "test_predictions.csv").open(encoding="utf-8", newline="") as source:
        for prediction in csv.DictReader(source):
            rows = by_method[prediction["method"]]
            sample = prediction["filename"]
            assert sample not in rows
            rows[sample] = prediction
    assert len(by_method) == len(metrics["test"]) == 26
    assert set(by_method) == set(metrics["test"])
    with (RUN / "split.csv").open(encoding="utf-8", newline="") as source:
        split = list(csv.DictReader(source))
    assert Counter(row["split"] for row in split) == metrics["split_counts"]
    assert len({row["filename"] for row in split}) == len(split) == 3665
    expected_samples = {row["filename"]: row for row in split if row["split"] == "test"}
    assert len(expected_samples) == 762
    baseline = by_method["fixed112"]
    for method, rows in by_method.items():
        assert rows.keys() == expected_samples.keys()
        for name, row in rows.items():
            assert (row["wnid"], row["group"]) == (expected_samples[name]["class"], expected_samples[name]["size"])
            assert row["label"] == baseline[name]["label"]
        for group in ("overall", "small", "large"):
            selected = [row for row in rows.values() if group == "overall" or row["group"] == group]
            n = len(selected)
            correct = sum(row["label"] == row["predicted"] for row in selected)
            total_observations = sum(int(row["local_observations"]) for row in selected)
            stats = metrics["test"][method][group]
            assert (n, correct) == (stats["n"], stats["correct"])
            assert abs(total_observations / n - stats["mean_local_observations"]) < 1e-8
            assert abs(100 * correct / n - stats["top1"]) < 1e-8


def main():
    metrics = json.loads(read("metrics.json"))
    verify(metrics)
    test = metrics["test"]
    baseline = test["fixed112"]["overall"]["top1"]
    lines = [
        "# AES 双卡尺度评估",
        "",
        "通过 Bender 登录 AES，实际只使用物理 0、1 号 RTX A4500。PyTorch 版本为 "
        f"`{metrics['torch']}`。两张卡按整批分配同一数据，汇总时保持样本顺序。",
        "",
        "数据为原项目的 3,665 张 ImageNet 样本，拟合 2,065 张，校准 767 张，测试 762 张，排除早期试验 71 张。"
        "测试集包含小目标 259 张、大目标 503 张。固定基线与官方模型在核验批次的输出一致，"
        "权重与样本清单的 SHA-256 已核对。",
        "",
        "| 方案 | 改法 | 整体 Top-1 | 小目标 | 大目标 | 相对基线 | 平均局部观察数 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for method, item in test.items():
        overall = item["overall"]
        delta = overall["top1"] - baseline
        lines.append(f"| `{method}` | {describe(method)} | {overall['top1']:.2f}% | "
                     f"{item['small']['top1']:.2f}% | {item['large']['top1']:.2f}% | "
                     f"{delta:+.2f} pp | {overall['mean_local_observations']:.3f} |")
    best = test["fine_second96"]["overall"]
    paired = metrics["paired_vs_fixed112"]["fine_second96"]["overall"]
    lo, hi = paired["ci95_pp"]
    fine = json.loads(read("fine_scale_selection.json"))
    lines.extend([
        "",
        f"两次观察下，112 → 96 的测试分数最高，为 **{best['top1']:.2f}%（{best['correct']}/{best['n']}）**。"
        f"它纠正了 {paired['corrected']} 张基线错图，同时改错 {paired['regressed']} 张基线对图，"
        f"类别配对 95% 区间为 {lo:+.2f} 至 {hi:+.2f} 个百分点。",
        "",
        f"细尺度扫描由校准集选中的方法是 `{fine['chosen_by_calibration']}`。"
        "上表的 112 → 96 是测试集观察到的最高分。先前本机在 3,168 张未参与选择的相邻尺寸样本上"
        "对这条日程的独立复核为 −0.09 个百分点，因而仍把它作为候选，默认使用固定 112。",
        "",
        "第一次 AES 运行在细尺度选择一致性检查处中止。修正后细尺度打分在校准和推理均使用 GPU 上的 FP32 路径，"
        "最终动作及逐图候选预测一致性检查通过。",
        "",
        "- [完整指标](ucr-aes-2gpu/metrics.json) · [逐图预测](ucr-aes-2gpu/test_predictions.csv) · [划分](ucr-aes-2gpu/split.csv)",
        "- [完整运行日志](ucr-aes-2gpu/full-2gpu-fp32.log) · [首次运行日志](ucr-aes-2gpu/first-attempt.log) · [细尺度校准](ucr-aes-2gpu/fine_scale_selection.json)",
        "- [本机对照和独立复核](SCALE_EXPERIMENTS.md)",
    ])
    (ROOT / "AES_SCALE_RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Verified {len(test)} methods, 762 samples per method, GPU 0 and 1 and both transferred file digests")


if __name__ == "__main__":
    main()
