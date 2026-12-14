# AdaptiveNN 图像分类评测复现

**[查看测评结果与指标说明](RESULTS.md)**

[单视角融合与联合方案对比](RESULTS.md#单视角融合与联合方案) · [原版 PPO 与联合方案对比](RESULTS.md#原版-ppo-对照)

本项目比较 AdaptiveNN 原版 PPO、单视角分类融合和 MobileNetV4 全图与局部联合方案，也评测了观察窗口大小、选窗方式及编码分支。结果页解释 Top-1、Top-5、Macro Top-1、NLL、ECE、配对差值及置信区间。

## 数据集介绍

| 数据集 | 图片与本次样本 | 评测问题 |
| --- | --- | --- |
| **ImageNet-1K** | 1,000 类自然照片。使用完整验证集 50,000 张，并单列项目拟合和选型均未使用的 42,209 张。 | 比较各方案在原始任务上的分类表现，并检验收益能否延续到留出集。 |
| **ImageNet-R** | 绘画、卡通、雕塑等对 ImageNet 物体的不同呈现，共 200 类、30,000 张。 | 检验物体类别保持一致、图像风格改变时的识别表现。 |
| **ImageNetV2** | 按 ImageNet 类别重新采集的自然照片。MatchedFrequency 全量 10,000 张，其中 8,000 张曾用于门控拟合，2,000 张冻结留出。 | 用冻结留出集检验模型对同类新照片的泛化。 |
| **ImageNet-C** | 1,000 张留出原图，每类一张。对每张图评测高斯噪声、运动模糊、雾和 JPEG 压缩，各取强度 1、3、5，共 12,000 张失真图。 | 比较同一模型相对干净图的掉分，以及同一失真条件下两套方案的差距。 |
| **Caltech-101** | 由 101 类物体图片组成。评测取其中 10 个可映射到 ImageNet 标签的类别，共 645 张。 | 检验换到另一个物体图库后，对共有类别的识别表现。 |
| **Oxford-IIIT Pet** | 由 37 个猫狗品种的照片组成。评测取官方测试集中 10 个可映射到 ImageNet 标签的品种，共 998 张。 | 检验模型区分猫狗具体品种的能力。 |

[数据划分、标签范围与来源](RESULTS.md#评测口径)

## 用已保存的逐图预测复算

在仓库根目录运行。需要 Python 3.11 或 3.12 和 NumPy，普通 CPU 即可。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r evaluation/requirements-score.txt
python evaluation/reproduce.py --check
python evaluation/reproduce_external.py --check
python evaluation/reproduce_project.py --check
```

三个脚本分别核对跨数据集主表、原版 PPO 及 CPU 试跑、ImageNet-1K 与窗口实验。传入 `--output reproduced` 可导出 CSV。

## 从图像重新推理

包内包含评测入口、原始项目推理代码、冻结融合配置和样本清单。从图像重跑需要按说明取得数据及预训练权重。[推理入口与完整命令](evaluation/README.md)

[数据、图表和归档索引](ARCHIVE.md)
