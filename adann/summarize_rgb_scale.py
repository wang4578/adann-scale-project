import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    run = args.run
    metrics = json.loads((run / "metrics.json").read_text())
    protocol = json.loads((run / "protocol.json").read_text())
    stage = metrics["stages"][-1]
    names = {"fixed": "Fixed 112", "rgb": "RGB-guided", "random": "Random size"}
    groups = ["small", "large"]
    methods = list(metrics["methods"])
    deltas = [metrics["paired_vs_fixed"]["rgb"][g][stage]["delta_top1_pp"] for g in groups]
    intervals = [metrics["paired_vs_fixed"]["rgb"][g][stage]["paired_class_bootstrap95_pp"] for g in groups]
    verdict = "RGB两组Top-1点估计均未超过固定112窗口。" if all(d <= 0 for d in deltas) else "RGB两组Top-1点估计均超过固定窗口。" if all(d > 0 for d in deltas) else "RGB在大小目标两组的表现方向不同。"
    uncertainty = "两组配对差值95%区间均包含0，当前样本不能证明稳定收益或稳定退化。" if all(lo <= 0 <= hi for lo, hi in intervals) else "配对差值区间见下文，当前结果仍限于一个权重和一份样本。"
    lines = [
        "RGB引导窗口大小：小规模配对对比",
        "",
        "本轮结论",
        verdict,
        uncertainty,
        "",
        "实验设置",
        f"每组{metrics['samples_per_method'] // 2}张，同一批类别各提供一张小目标和一张大目标图像。",
        f"观察次数：{protocol['args']['steps']}。权重不重新训练，RGB规则在结果前冻结。",
        "小目标：预处理后最大可见同类目标框面积占比大于0且不超过10%。大目标：占比至少40%。",
        "三种方法使用相同图像、权重和预处理。目标框只用于分组。",
        "",
        "最后一次局部观察后的准确率",
    ]
    for group, label in zip(groups, ("小目标", "大目标")):
        lines.append(label)
        for mode in methods:
            row = metrics["methods"][mode][group][stage]
            lines.append(f"  {names[mode]}: {row['correct_top1']}/{row['samples']}，Top-1 {row['top1']:.2f}%，Top-5 {row['top5']:.2f}%")
        for mode in methods:
            if mode == "fixed":
                continue
            row = metrics["paired_vs_fixed"][mode][group][stage]
            lo, hi = row["paired_class_bootstrap95_pp"]
            lines.append(f"  {names[mode]}相对fixed：{row['delta_top1_pp']:+.2f}个百分点，纠错{row['corrected']}张，退化{row['regressed']}张，配对bootstrap95%区间[{lo:+.2f}, {hi:+.2f}]，McNemar p={row['mcnemar_exact_two_sided_p']:.4f}")
    lines.extend(["", "每次观察后的Top-1"])
    for group, label in zip(groups, ("小目标", "大目标")):
        for mode in methods:
            values = [f"{name}={metrics['methods'][mode][group][name]['top1']:.2f}%" for name in metrics["stages"]]
            lines.append(f"{label} {names[mode]}: " + ", ".join(values))
    lines.extend(["", "实际选择窗口"])
    for group, label in zip(groups, ("小目标", "大目标")):
        for step, row in enumerate(metrics["methods"]["rgb"]["scale_selection"][group], 1):
            lines.append(f"{label} 第{step}眼：{row['sides']}，160窗口可用比例{100 * row['side160_feasible_fraction']:.1f}%")
    lines.extend(["", "从选择记录得到的观察"])
    for group, label in zip(groups, ("小目标", "大目标")):
        hist = metrics["methods"]["rgb"]["scale_selection"][group]
        totals = {side: sum(row["sides"].get(side, 0) for row in hist) for side in ("80", "112", "160")}
        denominator = sum(totals.values())
        lines.append(f"{label}全部观察的边长计数：{totals}。160边长占{100*totals['160']/denominator:.1f}%。")
    lines.extend([
        "大窗口在靠近边缘的选点不可用，限制了160候选的使用机会。",
        "待检验的解释包括：固定尺度权重对新裁剪分布的适应不足，或颜色对比与任务相关证据不一致。当前实验未区分二者。",
        "下一步可比较固定80、112、160，区分尺度分布变化与RGB规则的作用。本次未据结果调整评分。",
    ])
    lines.extend(["", "计时辅助信息"])
    for mode in methods:
        row = metrics["methods"][mode]["timing"]
        lines.append(f"{names[mode]}：{row['repetitions']}次交错重复，batch摊销前向中位数{row['median']:.3f} ms/图，范围[{row['min']:.3f}, {row['max']:.3f}]")
    lines.extend([
        "单独RGB剖析中，主要GPU工作包括矩阵乘法和张量复制；cumsum与均值池化增加颜色统计工作。详见profiler.txt。",
        protocol["timing_scope"],
        protocol["fixed_timing_note"],
        "以上不等同于包含磁盘读取的单图延迟，本次不作部署加速结论。",
        f"图像预处理耗时{metrics['decode_seconds']:.2f}秒；第一轮所有方法前向、传输、日志与预测复制共{metrics['first_pass_wall_seconds']:.2f}秒。",
        "",
        "核验",
        json.dumps(metrics["equivalence"], ensure_ascii=False),
        f"每个方法覆盖{metrics['samples_per_method']}张，失败数{metrics['failures']}。",
        "粗看预测和第一次Actor位置在所有方法间一致。",
        "重复预测变动：" + json.dumps({mode: [x["top1_changes_from_first"] for x in metrics["methods"][mode]["prediction_consistency"]] for mode in methods}),
        "",
        "解释边界",
        "这是一个预先选定样本、一个预训练权重下的无训练启发式试验。",
        "差值区间跨0时，当前样本不支持稳定提升的判断。",
        "与随机尺度的差异才有助于区分颜色规则和改变尺度本身的作用。",
        "后续选点会受到新状态影响，不能将第二次观察的全部差异解释为独立尺度效应。",
        "原始模型文件未改动，全部改动保留在本地实验分支，未推送GitHub。",
    ])
    (run / "report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8-sig")
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={"width_ratios": [1.2, 1]})
    positions = np.arange(2)
    width = 0.23
    colors = {"fixed": "#7B7B83", "rgb": "#70177D", "random": "#B58C22"}
    for index, mode in enumerate(methods):
        values = [metrics["methods"][mode][group][stage]["top1"] for group in groups]
        bars = axes[0].bar(positions + (index - 1) * width, values, width, color=colors[mode], label=names[mode])
        axes[0].bar_label(bars, labels=[f"{v:.1f}%" for v in values], padding=3, fontsize=9)
    axes[0].set(xticks=positions, xticklabels=["Small targets", "Large targets"], ylabel="Top-1 accuracy (%)", ylim=(0, 100), title=f"Accuracy after {protocol['args']['steps']} local fixations")
    axes[0].legend(loc="upper left", fontsize=9, frameon=False)
    delta = [metrics["paired_vs_fixed"]["rgb"][g][stage]["delta_top1_pp"] for g in groups]
    intervals = [metrics["paired_vs_fixed"]["rgb"][g][stage]["paired_class_bootstrap95_pp"] for g in groups]
    errors = np.array([[d - ci[0], ci[1] - d] for d, ci in zip(delta, intervals)]).T
    axes[1].errorbar(positions, delta, yerr=errors, fmt="o", color=colors["rgb"], capsize=6, markersize=7)
    axes[1].axhline(0, color="#777777", linestyle="--", linewidth=1)
    axes[1].set(xticks=positions, xticklabels=["Small targets", "Large targets"], ylabel="RGB minus fixed (percentage points)", title="Paired difference with 95% bootstrap interval", xlim=(-0.5, 1.5))
    fig.suptitle(f"RGB crop-size pilot: {metrics['samples_per_method']//2} matched classes, {metrics['samples_per_method']//2} images per group", y=1.01)
    fig.text(0.05, -0.02, "Source: frozen pilot selection and metrics.json. Small area <=10%, large area >=40% after preprocessing. No retraining.", fontsize=9)
    fig.tight_layout()
    fig.savefig(run / "comparison.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(str(run / "report.txt"))


if __name__ == "__main__":
    main()
