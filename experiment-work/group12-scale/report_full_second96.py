import argparse
from collections import Counter
import csv
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent


def verify_images(rows):
    source = HERE.parents[1] / "data" / "imagenet" / "validation-index.jsonl"
    expected = {}
    with source.open(encoding="utf-8") as file:
        for line in file:
            row = json.loads(line)
            expected[row["filename"]] = (row["wnid"], row["class_index"])
    seen = set((HERE / "prior-pilot.txt").read_text(encoding="utf-8-sig").splitlines())
    for path in ("manifest.csv", "second96-independent-local/predictions.csv", "second96-multi-extreme-local/predictions.csv"):
        with (HERE / path).open(encoding="utf-8-sig", newline="") as file:
            seen.update(row["filename"] for row in csv.DictReader(file))
    assert len(seen) == 7791 and seen <= expected.keys()
    for row in rows:
        name = row["filename"]
        assert expected[name] == (row["wnid"], int(row["label"]))
        assert row["previously_used"] == str(int(name in seen))


def audit_results(rows, metrics):
    assert metrics["evaluated"] == len(rows) == 50000
    assert len({row["filename"] for row in rows}) == 50000
    assert set(Counter(row["wnid"] for row in rows).values()) == {50}
    assert len({row["wnid"] for row in rows}) == 1000
    assert metrics["config"]["baseline_sides"] == [112, 112, 112, 112]
    assert metrics["config"]["test_sides"] == [112, 96, 112, 112]
    assert metrics["config"]["gpu_devices"] == ["NVIDIA RTX A4500", "NVIDIA RTX A4500"]
    assert metrics["config"]["cuda_visible_devices"].split(",") == [
        "GPU-f3bb7da9-035c-6ab8-8233-47621175ef5e", "GPU-6ceec4ee-73cb-a2c7-242b-704838875b15"
    ]
    assert metrics["config"]["checkpoint_sha256"] == "b7413f83fb5b99aeba76ff60c66c3049c6c4f4232c6f530e5e414ee214b2a316"
    assert all(row["fixed_glance_prediction"] == row["second96_glance_prediction"] and
               row["fixed_focus1_prediction"] == row["second96_focus1_prediction"] for row in rows)
    unseen = [row for row in rows if row["previously_used"] == "0"]
    assert len(unseen) == 42209 and metrics["previously_used"] == 7791
    verify_images(rows)

    for group, subset in (("all", rows), ("unseen", unseen)):
        recorded = metrics["groups"][group]
        assert recorded["n"] == len(subset)
        for stage, values in recorded["stages"].items():
            yes = {}
            for model in ("fixed", "second96"):
                correct = [row[f"{model}_{stage}_prediction"] == row["label"] for row in subset]
                top5 = sum(int(row[f"{model}_{stage}_top5"]) for row in subset)
                assert sum(correct) == values[f"{model}_correct"]
                assert abs(100 * top5 / len(subset) - values[f"{model}_top5_pct"]) < 1e-9
                yes[model] = correct
            if "corrected" in values:
                transitions = Counter(zip(yes["fixed"], yes["second96"]))
                assert transitions[False, True] == values["corrected"]
                assert transitions[True, False] == values["regressed"]


def render(metrics, data_dir, report_dir):
    groups = metrics["groups"]
    lines = [
        "# ImageNet 全量验证对比",
        "",
        "## 原版和改动",
        "",
        "原版固定四次观察为 `112 → 112 → 112 → 112`。候选仅把第二眼改为 `96`，其余三次固定 112。"
        "两次和四次的分数来自同一条推理轨迹。第一眼结果和第二眼选点已逐批核对一致。"
        "96 的窗口仍被缩放为 112×112 输入局部编码器。",
        "",
        "两种日程都使用官方 AdaptiveNN-DeiT-S 权重、288×288 预处理、原版 Actor 和相同的图像批次。"
        "实际运行在 AES 的 0、1 两张 RTX A4500 上。",
        "",
        "## 全量指标",
        "",
        "| 范围 | 观察数 | 原版 Top-1 | 第二眼 96 Top-1 | 差值 | 原版 Top-5 | 第二眼 96 Top-5 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, label in (("all", "全量 50,000 张"), ("unseen", "未用于尺度选择的 42,209 张")):
        for count in (2, 4):
            v = groups[name]["stages"][f"focus{count}"]
            lines.append(f"| {label} | {count} | {v['fixed_top1_pct']:.3f}% | {v['second96_top1_pct']:.3f}% | "
                         f"{v['delta_pp']:+.3f} pp | {v['fixed_top5_pct']:.3f}% | {v['second96_top5_pct']:.3f}% |")

    lines.extend(("", "## 逐图配对差值", "", "| 范围 | 观察数 | 改对 | 改错 | 类别配对 95% 区间 |",
                  "| --- | ---: | ---: | ---: | ---: |"))
    for name, label in (("all", "全量"), ("unseen", "未用于尺度选择")):
        for count in (2, 4):
            v = groups[name]["stages"][f"focus{count}"]
            lo, hi = v["ci95_pp"]
            lines.append(f"| {label} | {count} | {v['corrected']} | {v['regressed']} | [{lo:+.3f}, {hi:+.3f}] pp |")

    main = groups["unseen"]["stages"]["focus2"]
    lo, hi = main["ci95_pp"]
    verdict = ("配对区间全为正，支持在本测试条件下有提升。" if lo > 0 else
               "配对区间全为负，支持在本测试条件下有下降。" if hi < 0 else
               "配对区间包含 0，本轮未验证稳定的准确率变化。")
    lines.extend(("", f"预先指定的主指标是未用于尺度选择图像的两次观察 Top-1，差值为 **{main['delta_pp']:+.3f} 个百分点**。{verdict}",
                  "", f"[完整指标]({data_dir.name}/metrics.json) · [逐图预测]({data_dir.name}/predictions.csv) · "
                  f"[运行配置]({data_dir.name}/run_config.json) · [服务器日志]({data_dir.name}/paired-50k.log)"))
    geometry = data_dir / "geometry.json"
    if geometry.is_file():
        lines.append(f"[标注框覆盖率诊断]({data_dir.name}/geometry.json)")
    (report_dir / "FULL_IMAGENET_COMPARISON.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, required=True)
    args = parser.parse_args()
    metrics = json.loads((args.results / "metrics.json").read_text(encoding="utf-8"))
    with (args.results / "predictions.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    audit_results(rows, metrics)
    render(metrics, args.results, args.results.parent)
    print("Verified 50,000 unique predictions, 42,209 unseen images, and all stage metrics on AES GPU 0 and 1")


if __name__ == "__main__":
    main()
