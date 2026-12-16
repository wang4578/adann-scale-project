# AdaNN 观察窗口尺度实验

基于 [AdaptiveNN](https://github.com/LeapLabTHU/AdaptiveNN)，研究局部观察窗口的大小如何影响 ImageNet 中大目标和小目标的识别。

## 项目结构

| 路径 | 内容与入口 |
| --- | --- |
| [`adann/`](adann/) | AdaptiveNN 模型、训练与推理代码，以及本项目的窗口选择和全图融合实验。 |
| [`datasets/imagenet-scale-5-90/`](datasets/imagenet-scale-5-90/) | ImageNet 大、小目标子集的标注、[图像清单](datasets/imagenet-scale-5-90/manifest.csv)和[筛选脚本](datasets/imagenet-scale-5-90/screen_imagenet.py)。原图见下方 ZIP。 |
| [`experiments/`](experiments/) | 早期窗口实验，包括 [RGB 选窗试验](experiments/rgb_scale_pilot/)和 [600 张图像的固定窗口消融](experiments/fixed_scale_ablation/run-same600/)。 |
| [`research/scale_ppo/`](research/scale_ppo/) | 联合学习窗口位置和连续边长。[训练入口](research/scale_ppo/scale_ppo.py)、[三个随机种子的训练记录](research/scale_ppo/full/)和 [Top-1 复核脚本](research/scale_ppo/check_top1.py)都在这里。 |
| [`research/ppo/`](research/ppo/) 和 [`research/ppo_boundary/`](research/ppo_boundary/) | PPO 续训循环、动作边界的对数概率计算及单元测试。 |
| [`experiment-work/group12-scale/`](experiment-work/group12-scale/) | 窗口搜索、分类融合与架构对照的配置、指标和逐图预测。最终方案见[全量架构实验记录](experiment-work/group12-scale/FULL_IMAGENET_ARCHITECTURE_EXPERIMENTS.md)。 |
| [`results-cpu/`](results-cpu/)、[`results-cuda/`](results-cuda/) 和 [`results-full-imagenet/`](results-full-imagenet/) | CPU、CUDA 基线和 ImageNet 全量验证结果。各目录均包含 `metrics.json` 和 `predictions.csv`。 |
| [`测评结果、代码和数据/`](测评结果、代码和数据/) | 跨数据集测评脚本、数据和图表。可查看[指标与结果](测评结果、代码和数据/RESULTS.md)或按[复现说明](测评结果、代码和数据/README.md)从逐图预测复算。 |
| [`测评模型源码与验证集索引/`](测评模型源码与验证集索引/vendor/project/) 和 [`测评剩余模型依赖/`](测评剩余模型依赖/vendor/project/adann/models/timm/) | 测评所用的模型源码、验证集索引和配套的 `timm` 依赖。 |
| [`docs/`](docs/) | 自适应窗口实验总表、架构改进报告和复现说明。 |

**根目录运行入口**

- 基线评估用 [`evaluate_baseline.py`](evaluate_baseline.py)，Windows 下也可使用 [`运行baseline.ps1`](运行baseline.ps1)。
- ImageNet 全量验证用 [`evaluate_full_validation.py`](evaluate_full_validation.py)，Windows 下可用 [`继续全量验证.ps1`](继续全量验证.ps1) 续跑。

[环境与运行说明](adann/GET_STARTED.md) · [官方 README、预训练权重与论文](adann/README.md)

[直接下载数据集 ZIP](https://github.com/wang4578/adann-scale-project/releases/download/imagenet-scale-5-90-v1/imagenet-scale-5-90.zip)

## 实验结果与复现

[全方案交接报告](docs/AdaptiveNN_全方案实验交接报告.docx) · [数据、权重和运行入口](docs/EXPERIMENT_REPRODUCTION.md) · [指标和逐图证据](experiment-work/group12-scale/)


## PPO 联合学习局部窗口位置与连续边长

固定框策略每步选择位置，窗口边长始终为 112 像素。联合策略增加一个连续动作，每步在 64 至 160 像素之间预测边长，再将窗口缩放到 112 × 112。两组都从官方权重出发，冻结视觉主干，在 8,000 张 ImageNetV2 图像上续训两轮。下表为第四次观察后的 Top-1，取三个随机种子的均值。

| 评估集 | 官方权重 | 固定框续训 | 动态框续训 | 动态减固定，百分点 | 配对 95% 区间，百分点 |
|---|---:|---:|---:|---:|---:|
| ImageNet，50,000 张 | 82.236% | 82.185% | 82.135% | −0.050 | [−0.167, +0.067] |
| ImageNetV2 留出，2,000 张 | 72.000% | 71.450% | 71.433% | −0.017 | [−0.650, +0.617] |

**策略学会了扩大观察范围，但准确率未见稳定提升。** ImageNet 四步的平均边长分别为 118.86、122.97、123.57 和 120.14 像素。两个差值的配对区间均包含零。这组结果来自完整验证集和 V2 留出集，未按目标大小分组。

[完整结果与消融](research/scale_ppo/结果.md) · [实验设计与本地复核](research/scale_ppo/README.md) · [训练源码](research/scale_ppo/scale_ppo.py) · [训练记录和逐图证据](research/scale_ppo/full/)
