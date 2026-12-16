# AdaNN 观察窗口尺度实验

基于 [AdaptiveNN](https://github.com/LeapLabTHU/AdaptiveNN)，研究局部观察窗口的大小如何影响 ImageNet 中大目标和小目标的识别。

## 项目结构

- [adann/](adann/) — AdaNN 官方源代码
- [datasets/imagenet-scale-5-90/](datasets/imagenet-scale-5-90/) — ImageNet 大、小目标子集、筛选代码与复现说明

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
