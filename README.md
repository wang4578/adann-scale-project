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



