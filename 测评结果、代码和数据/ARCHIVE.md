# 评测归档索引

## 数据与复现入口

| 评测内容 | 可追溯记录 |
| --- | --- |
| ImageNet-R 风格变化、ImageNetV2 新照片、ImageNet-C 图像失真、Caltech-101 跨图库、Oxford-IIIT Pet 品种识别 | [主表](data/benchmark-summary.csv) · [12 个失真条件](data/imagenet-c-top1-drop.csv) · [主表区间](data/top1-intervals.csv) · [来源清单](data/provenance/) |
| 原版 PPO 与单视角两种基线、官方粗看和四眼成绩 | [外部各读出指标](data/external-stages.csv) · [外部配对差值](data/external-paired.csv) |
| CPU 试跑、校验与外部数据集早期运行 | [CPU 成绩](data/diagnostic-scores.csv) · [CPU 配对](data/diagnostic-paired.csv) |
| 原版 ImageNet-1K、全量联合与分支、第二眼缩窗、600 张 RGB 与固定窗、762 张四眼选窗、早期 V2 留出 | [项目归档成绩](data/project-scores.csv) · [项目配对](data/project-paired.csv) · [逐图文件的原始归档路径](data/project/source-files.json) |
| 图像、模型权重、预处理、标签空间与运行命令 | [推理与数据准备](evaluation/README.md) |

外部预测为长表，每一行对应一个模型对一张图的预测。列 `sample_id` 是数据集内的相对文件标识，`group` 指失真类型和强度，或 `all`。 `class_index` 和 `rank_1` 至 `rank_5` 为从 0 开始的 ImageNet 类别编号。 `confidence` 是第一名概率，`true_probability` 是真实类别的概率。项目预测格式来自归档，保留各方案的前五名或缩窗实验记录的 Top-5 命中指示。项目预测只提供足够重算排名和配对指标的字段。 [类别顺序](evaluation/synsets.txt) · [预测文件](data/predictions/) · [项目预测](data/project/)

## 其他已归档指标

以下是原实验记录的工程与选窗指标。性能计时来自各实验的实际运行，按原日志口径保留。分类复算脚本读取已保存的预测。 [指标记录 JSON](data/provenance/archived-measurements.json)

| 指标 | 衡量的量与结果 |
| --- | --- |
| 窗口边长、观察次数、前向次数 | 边长描述单次覆盖视野。次数分别记录局部编码和整条模型前向调用。按需镜像的调用率是启用额外镜像分支的图像比例，该比例影响平均观察次数。 |
| 边界可用率、越界次数、填充占比 | 合法窗口需按原 Actor 中心放进画面。固定 160 的第二眼请求有 502/600 张越界，平均窗外填充占比为 17.57%。回退方案用 112 处理放不下的请求。 |
| 目标覆盖率、窗内目标面积占比 | 前者以可见标注框面积为分母，后者以观察窗口面积为分母，分别描述保留了多少目标和画面里有多少是目标。分组诊断使用标注框做事后统计。 |
| 第一眼选窗诊断 | 第一眼在同一中心比较合法候选。600 张里至少有一种合法边长答对的有 437 张，RGB 实际命中 406 张，漏掉 31 张有可用正确边长的图。437/600 是利用真实标签得到的事后上限。 |
| 选点改位率与偏移 | 改位率统计观察中心变化的图像比例。偏移描述中心移动距离，原架构实验以源像素计。可和 Top-1 配对结果一起判断改动频率与收益。 |
| 前向均摊时间（ms/图） | 将同步批量前向时间除以图数。固定窗 80／112／160 的五次重复中位数为 3.452／3.378／3.414 ms/图，包含裁剪日志及辅助全图分支，排除图像解码、向 GPU 传输和日志回传。 |
| 总运行耗时（s、ms/图） | 外部运行的 `total_wall_seconds_all_models` 和 `wall_ms_per_image_all_models` 覆盖同批图像解码、预处理、所有模型前向及逐图结果写出。两项是整个评估流程的耗时，不能据此比较单个模型的延迟。 |
| 峰值显存 | 原版全量复现日志为 523.03 MB 的 PyTorch 峰值已分配显存，使用 RTX 4060 Ti、batch size 64、CUDA AMP。设备、批大小和分配口径影响此值。 |
| 运算量估算（GMAC）与参数量 | GMAC 以十亿次乘加计数。匹配视野设置下，原全图分支估算 2.245 GMAC，替换的 MobileNetV4 分支估算 2.023 GMAC，后者有 11,074,648 个预训练参数。数字描述全图分支开销和模型大小。 |
| ImageNet-C mCE | 标准基准将模型的各类失真错误按 AlexNet 在同类失真的错误归一化，再跨失真类型平均。此项目报告所选四种失真在三档强度上的 Top-1 与掉分。 [ImageNet-C 原论文](https://arxiv.org/abs/1903.12261) |

## 项目开发归档

项目快照为 `d0b5eb929e83142e34193805f6e419dd49abcfd7`。本包保留主要结果表、逐图记录和冻结推理资产。下列更早的候选试验可用项目归档查看详细表和对应训练配置。

| 项目试验 | 归档结论 |
| --- | --- |
| 离散边长扫查、连续边长、岭回归、MLP | 早期 762 张扫查在两次观察的设定下发现第二眼 96 的小幅收益。42,209 张留出复验中两眼 Top-1 下降 0.223 pp，四眼 MLP 测试的整体 Top-1 也低于同批固定窗。 [尺度扫查](https://github.com/wang4578/adann-scale-project/blob/d0b5eb929e83142e34193805f6e419dd49abcfd7/experiment-work/group12-scale/AES_SCALE_RESULTS.md) · [复算表](data/project-scores.csv) |
| 单视角分类读出 | 四眼和全图读出融合在当次 50,000 张运行上由 82.280% 提升到 82.484%，42,209 张留出集提升 0.254 pp。 [读出融合记录](https://github.com/wang4578/adann-scale-project/blob/d0b5eb929e83142e34193805f6e419dd49abcfd7/experiment-work/group12-scale/FULL_IMAGENET_READOUT_FUSION.md) |
| 多视角、镜像及紧裁剪 | 同一次预算对照中，四视角 16 次局部观察的 Top-1 达 83.008%；增加紧裁剪及镜像至六视角 24 次局部观察后为 83.074%。较低触发率的按需镜像使用平均 4.903 次观察，Top-1 为 82.744%。 [多视角记录](https://github.com/wang4578/adann-scale-project/blob/d0b5eb929e83142e34193805f6e419dd49abcfd7/experiment-work/group12-scale/FULL_IMAGENET_VIEW_FRONTIER.md) · [紧裁剪记录](https://github.com/wang4578/adann-scale-project/blob/d0b5eb929e83142e34193805f6e419dd49abcfd7/experiment-work/group12-scale/FULL_IMAGENET_TIGHT_VIEW_COMPARISON.md) |
| 覆盖感知选点 | 加入覆盖记录的第二眼改位率为 73.530%。全量融合 Top-1 从该轮基线的 82.484% 到 82.534%，留出集由 82.980% 到 82.968%。 [选点实验记录](https://github.com/wang4578/adann-scale-project/blob/d0b5eb929e83142e34193805f6e419dd49abcfd7/experiment-work/group12-scale/FULL_IMAGENET_COVERAGE_ACTOR.md) |
| 回写、局部记忆、特征适配、全图分辨率、蒸馏 | 项目按轮次比较候选。RTX 4060 Ti 同卡实验中，门控回写与局部记忆的组合由单视角 82.510% 提升到 82.716%。同批的最终全图与局部联合为 83.616%。 [完整架构实验](https://github.com/wang4578/adann-scale-project/blob/d0b5eb929e83142e34193805f6e419dd49abcfd7/experiment-work/group12-scale/FULL_IMAGENET_ARCHITECTURE_EXPERIMENTS.md) · [同卡逐图复算](data/project-paired.csv) |

评测工作簿里的 ResNet-50 备选复跑属于历史计划，本包无该项项目实测。ImageNet-C 的标准全量协议列为背景，发布的是固定留出子集的实测。

## PPO 的 GitHub 来源

通过 GitHub 下载并比较了主分支 `644588d4f8decf1be88dd8ccb9a6621a9eb546d8` 和实验分支 `504f65c1e8d29517bfea3786f821f9da20bc6966`。两份归档中的 `adann/main_ppo.py` 和 `adann/engine_ppo.py` 内容相同，统一换行后也与 AdaptiveNN 官方源码一致。主分支新增的内容为评测 Markdown、CSV、图表和 README 更新。 [主分支归档](https://github.com/wang4578/adann-scale-project/tree/644588d4f8decf1be88dd8ccb9a6621a9eb546d8) · [实验分支归档](https://github.com/wang4578/adann-scale-project/tree/504f65c1e8d29517bfea3786f821f9da20bc6966) · [官方源码](https://github.com/LeapLabTHU/AdaptiveNN/tree/020bf8d33271d7b02e2e63829e4b13d987868b89)

独立的 50,000 张原版复现、ImageNet-1K 同卡配对预测和留出清单来自项目归档。包内 ImageNet-1K 同卡预测与留出清单已逐字节和下载件核对。外部数据集的 PPO 列从项目评测保存的 `official_focus4` 记录复算。对应官方 checkpoint 的 SHA-256 为 `b7413f83fb5b99aeba76ff60c66c3049c6c4f4232c6f530e5e414ee214b2a316`。 [50,000 张原版结果](https://github.com/wang4578/adann-scale-project/blob/644588d4f8decf1be88dd8ccb9a6621a9eb546d8/results-full-imagenet/metrics.json) · [同卡配对结果目录](https://github.com/wang4578/adann-scale-project/tree/644588d4f8decf1be88dd8ccb9a6621a9eb546d8/experiment-work/group12-scale/full-val-architecture-aes/mobile-global) · [外部逐图预测](data/predictions/)

[返回测评结果](RESULTS.md)
