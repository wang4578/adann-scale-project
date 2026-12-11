# AdaNN 观察窗口尺度实验

基于 [AdaptiveNN](https://github.com/LeapLabTHU/AdaptiveNN)，研究局部观察窗口的大小如何影响 ImageNet 中大目标和小目标的识别。

## 项目结构

- [adann/](adann/) — AdaNN 官方源代码
- [datasets/imagenet-scale-5-90/](datasets/imagenet-scale-5-90/) — ImageNet 大、小目标子集、筛选代码与复现说明

[环境与运行说明](adann/GET_STARTED.md) · [官方 README、预训练权重与论文](adann/README.md)

[直接下载数据集 ZIP](https://github.com/wang4578/adann-scale-project/releases/download/imagenet-scale-5-90-v1/imagenet-scale-5-90.zip)

## 实验结果与复现

[全方案交接报告](docs/AdaptiveNN_全方案实验交接报告.docx) · [数据、权重和运行入口](docs/EXPERIMENT_REPRODUCTION.md) · [指标和逐图证据](experiment-work/group12-scale/)
# 图像分类评测汇总

对比项目中两套冻结方案。单视角基线使用 AdaptiveNN 全图编码和分类融合，联合方案将全图编码分支换为 MobileNetV4，并融合四次 AdaptiveNN 局部观察。所有推理使用同一台 NVIDIA RTX 6000 Ada Generation，batch size 为 32。 [项目模型设置](https://github.com/wang4578/adann-scale-project/blob/d0b5eb929e83142e34193805f6e419dd49abcfd7/experiment-work/group12-scale/FULL_IMAGENET_ARCHITECTURE_EXPERIMENTS.md#L102-L106)

## 三个数据集的统一结果

每格按 **单视角基线 → MobileNetV4 联合方案（联合减基线）** 排列。准确率和 ECE 用百分比表示，括号内差值为百分点（pp）。Macro Top-1 按类别等权平均，ECE 使用 15 个等宽分箱。NLL 使用自然对数，NLL 和 ECE 越低越好。

| 数据集 | 评测口径 | Top-1 | Top-5 | Macro Top-1 | NLL ↓ | ECE ↓ |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **ImageNet-R 全量** | 30,000 张 · 200 类 | 44.81% → 46.26% (+1.45) | 60.64% → 62.24% (+1.61) | 47.13% → 48.69% (+1.56) | 2.9440 → 2.8127 (−0.1313) | 13.72% → 12.01% (−1.70) |
| **ImageNetV2 全量** | MatchedFrequency，10,000 张 · 1,000 类，含 8,000 张拟合图 | 71.30% → 73.27% (+1.97) | 90.27% → 91.46% (+1.19) | 71.30% → 73.27% (+1.97) | 1.2269 → 1.1183 (−0.1086) | 7.73% → 5.61% (−2.12) |
| **ImageNetV2 留出集** | 冻结留出，2,000 张 · 1,000 类 | 71.20% → 73.40% (+2.20) | 89.85% → 90.70% (+0.85) | 71.20% → 73.40% (+2.20) | 1.2369 → 1.1373 (−0.0996) | 7.27% → 5.53% (−1.74) |
| **ImageNet-C 干净对照** | 1,000 张留出原图 · 每类 1 张 | 82.80% → 83.60% (+0.80) | 96.30% → 96.60% (+0.30) | 82.80% → 83.60% (+0.80) | 0.6875 → 0.6475 (−0.0399) | 3.45% → 2.78% (−0.67) |
| **ImageNet-C 留出子集** | 同一批 1,000 张原图的 12 个失真条件，共 12,000 张 | 62.67% → 61.79% (−0.88) | 82.46% → 81.51% (−0.95) | 62.67% → 61.79% (−0.88) | 1.8060 → 1.7982 (−0.0077) | 4.81% → 2.37% (−2.44) |

[下载汇总表 CSV](data/benchmark-summary.csv)

## ImageNet-C 各强度的 Top-1 掉分

每个点用**同一方案在干净原图上的 Top-1 减去该强度下的 Top-1**。单视角和联合方案的干净对照分别为 82.8% 和 83.6%，所以纵轴越高表示相对自身掉分越多。四个面板共用纵轴，每个条件都使用同一批 1,000 张留出原图。

<img width="960" height="660" alt="imagenet-c-top1-drop" src="https://github.com/user-attachments/assets/07c9eed6-814d-4815-987e-bd78df2676fa" />


| 失真 | 强度 | 单视角 Top-1 | 联合 Top-1 | 联合 − 单视角（pp） | 单视角掉分（pp） | 联合掉分（pp） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 高斯噪声 | 1 | 76.2% | 75.5% | −0.7 | 6.6 | 8.1 |
| 高斯噪声 | 3 | 66.7% | 64.9% | −1.8 | 16.1 | 18.7 |![Uploading imagenet-c-top1-drop.png…]()

| 高斯噪声 | 5 | 41.7% | 36.2% | −5.5 | 41.1 | 47.4 |
| 运动模糊 | 1 | 76.1% | 77.3% | +1.2 | 6.7 | 6.3 |
| 运动模糊 | 3 | 58.4% | 57.8% | −0.6 | 24.4 | 25.8 |
| 运动模糊 | 5 | 33.6% | 32.6% | −1.0 | 49.2 | 51.0 |
| 雾 | 1 | 73.8% | 75.7% | +1.9 | 9.0 | 7.9 |
| 雾 | 3 | 66.5% | 67.6% | +1.1 | 16.3 | 16.0 |
| 雾 | 5 | 57.5% | 48.7% | −8.8 | 25.3 | 34.9 |
| JPEG 压缩 | 1 | 74.7% | 76.3% | +1.6 | 8.1 | 7.3 |
| JPEG 压缩 | 3 | 70.3% | 71.6% | +1.3 | 12.5 | 12.0 |
| JPEG 压缩 | 5 | 56.5% | 57.3% | +0.8 | 26.3 | 26.3 |

[下载掉分图的数据 CSV](data/imagenet-c-top1-drop.csv)

## 结果解读

- **艺术风格与新照片。** ImageNet-R 全量的 Top-1 差值为 +1.45 pp，95% 置信区间为 [+1.07, +1.84] pp。ImageNetV2 冻结留出集的差值为 +2.20 pp，95% 置信区间为 [+1.15, +3.25] pp。V2 的泛化结果使用冻结留出集口径。
- **Top-1 提升的条件。** 联合方案在 JPEG 压缩的三个强度、一级运动模糊、一级与三级雾上的点估计更高。最大正差值出现在一级雾，为 +1.9 pp。
- **Top-1 下降的条件。** 联合方案在高斯噪声的三个强度、三级和五级运动模糊、五级雾上的点估计更低。五级雾的差距最大（−8.8 pp），其次是五级高斯噪声（−5.5 pp）。两套方案在所有失真条件下均较各自的干净对照掉分。
- **失真汇总。** 合并 12 个条件，单视角掉 20.13 pp，联合方案掉 21.81 pp。两套方案的失真 Top-1 差值为 −0.875 pp，95% 置信区间为 [−1.53, −0.22] pp。重采样以原图 ID 为单位，把同一张图的不同失真版本保留在同一簇。

## 评测口径

- **ImageNet-R** 使用官方 30,000 张图并按官方 200 类评分。V2 和 C 按完整 1,000 类评分，跨数据集比较以各自内部的方案差值为主。 [ImageNet-R 发布说明](https://github.com/hendrycks/imagenet-r#imagenet-r)
- **ImageNetV2** 使用 MatchedFrequency。全量含 8,000 张曾参与联合方案门控组件拟合的图和 2,000 张冻结留出图。 [ImageNetV2 版本说明](https://github.com/modestyachts/ImageNetV2#test-set-versions) · [项目拟合记录](https://github.com/wang4578/adann-scale-project/blob/d0b5eb929e83142e34193805f6e419dd49abcfd7/experiment-work/group12-scale/full-val-architecture-aes/recurrent/recurrent-fit.json#L106-L110)
- **ImageNet-C** 从项目未用于拟合或选型的 42,209 张原图中固定每类抽 1 张，种子为 42。四种失真各测强度 1、3、5，共 12 个条件。干净组使用原始照片，发布版失真图在生成时先缩放短边至 256，再中心裁剪至 224 × 224。图中的掉分同时反映失真和预裁剪差异。 [项目划分](https://github.com/wang4578/adann-scale-project/blob/d0b5eb929e83142e34193805f6e419dd49abcfd7/experiment-work/group12-scale/FULL_IMAGENET_ARCHITECTURE_EXPERIMENTS.md#L3) · [ImageNet-C 官方数据](https://zenodo.org/records/2235448) · [生成代码](https://github.com/hendrycks/robustness/blob/master/ImageNet-C/create_c/make_imagenet_c.py#L515-L523)
