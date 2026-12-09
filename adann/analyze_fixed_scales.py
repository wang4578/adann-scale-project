import argparse
from collections import defaultdict
from copy import deepcopy
import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from evaluate_rgb_scale import save, sha256


def weighted_cluster_interval(reference, candidate, rows, seed):
    clusters = defaultdict(list)
    for i, row in enumerate(rows):
        clusters[row["class_index"]].append(i)
    differences = np.asarray(candidate, dtype=float) - np.asarray(reference, dtype=float)
    totals = np.array([differences[indices].sum() for indices in clusters.values()])
    counts = np.array([len(indices) for indices in clusters.values()])
    rng = np.random.default_rng(seed)
    draw = rng.integers(len(counts), size=(10000, len(counts)))
    means = totals[draw].sum(1) / counts[draw].sum(1)
    return np.percentile(means * 100, [2.5, 97.5]).tolist()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    run = args.run
    raw = run / "metrics-inference.json"
    if not raw.exists():
        shutil.copyfile(run / "metrics.json", raw)
    metrics = deepcopy(json.loads(raw.read_text()))
    protocol = json.loads((run / "protocol.json").read_text())
    rows = json.loads((run / "selection.json").read_text())["rows"]
    prior = Path(protocol["previous_run"])
    records = {
        mode: json.loads((run / f"predictions-{mode}.json").read_text())
        for mode in ("fixed80", "fixed112", "fixed160", "legal160")
    }
    records["rgb"] = json.loads((prior / "predictions-rgb.json").read_text())
    records["random"] = json.loads((prior / "predictions-random.json").read_text())
    baseline = records["fixed112"]
    central_indices = [i for i, r in enumerate(baseline) if r["crop_trace"][0]["feasible"][2]]
    central_rows = [rows[i] for i in central_indices]
    for mode, paired in metrics["central_first_step"]["paired_vs_fixed112"].items():
        for stage in ("glance", "focus_1"):
            ref = [baseline[i]["top5"][stage][0] == rows[i]["class_index"] for i in central_indices]
            cand = [records[mode][i]["top5"][stage][0] == rows[i]["class_index"] for i in central_indices]
            paired["overall"][stage]["paired_class_bootstrap95_pp"] = weighted_cluster_interval(ref, cand, central_rows, 42)
            paired["overall"][stage]["bootstrap_estimand"] = "Image-weighted mean. Resample whole class clusters and divide by resampled image count."
    metrics["analysis"] = {
        "source": str(Path(__file__).resolve()),
        "source_sha256": sha256(Path(__file__)),
        "raw_metrics_sha256": sha256(raw),
        "correction": "Only central-subset overall bootstrap intervals use image-weighted cluster resampling, since selected class clusters may have one or two images. Per-size groups each contain at most one image per class and are unchanged.",
        "actual_preprocessing": {"resize_short_side": 311, "center_crop": [288, 288], "mean": [.485, .456, .406], "std": [.229, .224, .225]},
        "oracle_caveat": "Ground-truth-assisted offline diagnostic only. No oracle selection is used during model inference.",
    }
    save(run / "metrics.json", metrics)
    names = {"fixed80": "Fixed80", "fixed112": "Fixed112", "fixed160": "Fixed160 padded", "legal160": "160 if legal, else112", "rgb": "RGB-guided", "random": "Random size"}
    lines = [
        "固定窗口大小消融：与RGB首版使用完全相同的600张数据",
        "",
        "实验设置",
        "同一300个类别，每类各一张小目标和大目标图像。每组300张，共600张。",
        "使用上轮selection.json原始字节，权重、预处理、batch16、两次局部观察不变。",
        "物理窗口边长80、112、160，均采样成112乘112的网络输入，不重新训练。",
        "保留actor中心，不按窗口大小移动中心。固定160越界时使用原版采样器的归一化零填充，对应ImageNet均值颜色。",
        "legal160辅助对照仅在160完全位于图像内时使用160，否则退回112。",
        "RGB与随机结果引用上轮已冻结的预测，固定112重跑全部600张Top-5与上轮逐项一致。",
        "",
        "两次局部观察后的Top-1",
    ]
    for group, label in (("small", "小目标"), ("large", "大目标")):
        lines.append(label)
        for mode in names:
            v = metrics["methods"][mode][group]["focus_2"]
            lines.append(f"  {names[mode]}: {v['correct_top1']}/{v['samples']} = {v['top1']:.2f}%")
        for mode in ("fixed80", "fixed160", "legal160", "rgb"):
            p = metrics["paired_vs_fixed112"][mode][group]["focus_2"]
            lo, hi = p["paired_class_bootstrap95_pp"]
            lines.append(f"  {names[mode]}相对112：{p['delta_top1_pp']:+.2f}个百分点，纠错{p['corrected']}、退化{p['regressed']}，配对95%区间[{lo:+.2f}, {hi:+.2f}]，McNemar p={p['mcnemar_exact_two_sided_p']:.5f}")
    lines.extend(["", "第一眼在160完全可放入图像的共同子集"])
    for group, label in (("small", "小目标"), ("large", "大目标")):
        for mode in ("fixed80", "fixed112", "fixed160", "rgb"):
            v = metrics["central_first_step"][mode][group]["focus_1"]
            lines.append(f"{label} {names[mode]}: {v['correct_top1']}/{v['samples']} = {v['top1']:.2f}%")
    lines.extend([
        "该子集由原版第一次选点预先确定。这里比较的都是第一眼，同一初始状态、同一中心且图像窗口未越界。",
        "第二眼之后选点会随状态变化，本轮不把两眼累计差异解释为完全独立的尺寸效应。",
        "",
        "第一眼RGB评分规则的直接诊断",
        "已逐图核对：RGB选中某个尺寸时，其第一眼Top-5与对应固定尺寸完全一致。",
        "可用尺寸只包括80、112及该位置合法的160，越界160不进入诊断候选。",
    ])
    totals = {"available": 0, "caught": 0, "broken": 0}
    for group, label in (("small", "小目标"), ("large", "大目标")):
        d = metrics["first_step_selector_diagnosis"]["groups"][group]
        available = d["available_scale_oracle_correct"] - d["fixed112_correct"]
        caught = d["rgb_corrected_wrong112"]
        broken = d["rgb_broke_correct112"]
        totals["available"] += available
        totals["caught"] += caught
        totals["broken"] += broken
        lines.extend([
            f"{label}：112错误但有其他合法尺寸能认对的{available}张，RGB救回{caught}张。",
            f"RGB还把原本112正确的{broken}张变成错误；RGB选错但存在正确尺寸的共{d['rgb_missed_available_correct_scale']}张。",
            f"所有合法尺寸都认错的{d['all_available_scales_wrong']}张。",
        ])
    lines.extend([
        f"合计可由合法替代尺度救回{totals['available']}张，RGB仅救回{totals['caught']}张，同时破坏{totals['broken']}张原本正确预测。",
        "这是用真实标签事后检查候选尺寸的诊断，不是可部署算法效果，不能把oracle上限当作模型准确率。",
        "",
        "边界记录",
    ])
    for group, label in (("small", "小目标"), ("large", "大目标")):
        for step, row in enumerate(metrics["methods"]["fixed160"]["windows"][group], 1):
            lines.append(f"{label} 固定160第{step}眼：{row['requested_out_of_bounds']}/300越界，平均窗口外填充面积占比{100*row['mean_padding_fraction']:.2f}%。")
    lines.extend([
        "",
        "本轮解释",
        "统一缩小到80没有改善两组整体准确率。统一放大到160对小目标明显不利，大目标累计准确率与112持平。",
        "160越界退回112后，小目标仍下降，大目标只多认对1张，差值区间含0。",
        "在第一眼图像窗口未越界的小目标共同子集中，160仍低于112，因此小目标损失不能全部归因于图像越界填充。",
        "同时，RGB规则确实错过了可认对的尺寸。当前证据支持两个问题并存：固定尺度权重下任意改尺寸未必获益，RGB评分也没有选好。",
        "本轮没有区分预训练尺度适配、细节稀释与颜色线索偏离任务的各自作用，不能据此宣布多尺度无效。",
        "小目标适合更小框、大目标适合更大框的简单假设没有得到这轮整体结果支持。",
        "",
        "核验和计时",
        json.dumps(metrics["equivalence"], ensure_ascii=False),
        "每个新方法600张，零失败。四组五次重复的Top-1预测均一致。",
    ])
    for mode in ("fixed80", "fixed112", "fixed160", "legal160"):
        t = metrics["methods"][mode]["timing"]
        lines.append(f"{names[mode]}：{t['repetitions']}次交错前向，batch摊销中位数{t['median']:.3f} ms/图，范围[{t['min']:.3f}, {t['max']:.3f}]。")
    lines.extend([
        protocol["timing_scope"],
        "计时仅为辅助记录，不作为部署加速结论。GPU起始负载：" + protocol["gpu_initial_load"],
        "",
        "复现",
        "在仓库根目录运行：",
        "python adann/evaluate_fixed_scales.py --output experiments/fixed_scale_ablation/another-run",
        "python adann/analyze_fixed_scales.py experiments/fixed_scale_ablation/another-run",
        "保持第一次实验目录可用，以读取冻结样本和RGB预测。",
    ])
    (run / "report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8-sig")
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    modes = ["fixed80", "fixed112", "fixed160", "rgb"]
    colors = ["#567CA4", "#81818A", "#70177D", "#B58C22"]
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(2)
    width = .19
    for j, mode in enumerate(modes):
        values = [metrics["methods"][mode][group]["focus_2"]["top1"] for group in ("small", "large")]
        bars = ax.bar(x + (j - 1.5) * width, values, width, color=colors[j], label=names[mode])
        ax.bar_label(bars, labels=[f"{value:.2f}%" for value in values], padding=3, fontsize=9)
    ax.set(xticks=x, xticklabels=["Small targets (n=300)", "Large targets (n=300)"], ylabel="Top-1 accuracy (%)", ylim=(0, 100), title="Fixed crop-size ablation: same 600 images, 2 local fixations")
    ax.legend(frameon=False, loc="upper left", ncol=2)
    fig.text(.03, -.015, "Physical sides 80/112/160, encoder input112. Fixed160 keeps the actor center and uses normalized-zero padding outside the image.", fontsize=8)
    fig.tight_layout()
    fig.savefig(run / "comparison.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(str(run / "report.txt"))


if __name__ == "__main__":
    main()
