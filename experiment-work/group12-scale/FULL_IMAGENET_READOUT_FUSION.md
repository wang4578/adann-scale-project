# AdaptiveNN 全量实验：融合多次观察和全图预测

## 原版方法与改动

原版固定步数评估读取最后一次局部观察的分类输出。官方模型的前向代码还会计算粗看、各次局部观察，以及一个 160×160 全图分类输出。本次保留官方 AdaptiveNN-DeiT-S 权重、Actor、112×112 局部窗口和状态回写。改动集中在分类端。

- **两次观察**。对粗看、第一眼、第二眼和全图预测分别做温度校准，再按开发集拟合的固定权重混合概率。
- **四次观察**。对粗看、四次局部观察和全图预测做温度校准。根据预测置信度、前两类的概率差、熵，以及各输出与末次观察的预测是否一致，为每张图计算融合权重。

每张图仍执行原版前向。两种方案分别使用 2 次、4 次局部观察，以及同一基线前向已包含的粗看和全图分支。融合额外执行温度缩放、概率加权及四次观察方案的小型门控。此次测量分类准确率，端到端延迟未测。结论适用于此次采用的官方前向实现。

## 全量 ImageNet-1K 对照

| 局部观察数 | 分类决策 | 基线 Top-1 | 方案 Top-1 | Top-1 差值 | 基线 Top-5 | 方案 Top-5 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 2 | 仅融合观察历史 | 81.162% | 81.176% | +0.014 pp | 95.424% | 95.484% |
| 2 | 观察历史 + 全图 | 81.162% | **81.464%** | **+0.302 pp** | 95.424% | 95.690% |
| 4 | 仅融合观察历史 | 82.280% | 82.362% | +0.082 pp | 95.930% | 95.948% |
| 4 | 观察历史 + 全图 | 82.280% | **82.484%** | **+0.204 pp** | 95.930% | 96.052% |

50,000 张逐图配对。两次观察的全图融合改对 603 张、改错 452 张，净增 151 张，Top-1 差值的类别聚类 bootstrap 95% 区间为 [+0.176, +0.430] pp。四次观察的全图融合改对 416 张、改错 314 张，净增 102 张，区间为 [+0.096, +0.318] pp。区间均以 4,000 次按 ImageNet 类别重采样计算。逐图复核发现，本轮基线的 Top-1 类别和 Top-5 命中与上一轮全量实验完全一致。

## 独立检验

此前使用过的 7,791 张按类别互斥划分为拟合 5,445 张、挑方案 2,346 张。分别在两个观察预算、两类输出组合下评估四种融合规则，按挑方案集 Top-1 各冻结一个候选，再计算全量和独立部分的结果。两次观察的全图融合在挑方案集比基线少判对 1 张，按预设规则作为该类融合候选保留。下表列出在其余 42,209 张上的结果。

| 局部观察数 | 分类决策 | 基线 Top-1 | 方案 Top-1 | 差值及 95% 区间 | 改对 / 改错 |
| ---: | --- | ---: | ---: | --- | ---: |
| 2 | 仅融合观察历史 | 81.717% | 81.753% | +0.036 pp [−0.083, +0.151] | 294 / 279 |
| 2 | 观察历史 + 全图 | 81.717% | 82.061% | **+0.344 pp [+0.205, +0.488]** | 517 / 372 |
| 4 | 仅融合观察历史 | 82.726% | 82.826% | +0.100 pp [+0.014, +0.187] | 204 / 162 |
| 4 | 观察历史 + 全图 | 82.726% | 82.980% | **+0.254 pp [+0.136, +0.376]** | 362 / 255 |

仅融合观察历史的四次方案在全量和独立部分均为正，幅度较小。加入全图预测的方案在两个预算下都获得更高的全量 Top-1 和 Top-5。这个结果支持把全局语义和局部证据留到分类决策阶段一起使用。两类方案的输出组合和融合规则都可能影响准确率，这里衡量的是整套分类决策的收益。

## 按目标尺寸查看

项目原有的大小目标子集全部属于此前使用过的数据。以下为描述性结果。

| 局部观察数 | 小目标 1,106 张 Top-1 | 大目标 2,559 张 Top-1 |
| ---: | --- | --- |
| 2 | 65.642% → 64.738%（−0.904 pp） | 83.392% → 83.431%（+0.039 pp） |
| 4 | 68.535% → 68.174%（−0.362 pp） | 84.174% → 84.408%（+0.234 pp） |

四次全图融合的小目标差值区间为 [−1.148, +0.422] pp，大目标为 [−0.157, +0.643] pp。两次方案也呈现小目标准确率下降、大目标略升的趋势。上一轮缩小第二眼窗口的独立结果见 [固定窗口对照](FULL_IMAGENET_COMPARISON.md)。

## 试验记录

下表为筛选集 Top-1。同行的四种融合规则共享同一固定步数基线。粗体标记进入全量比较的方案。

| 局部观察数 | 使用的输出 | 基线 | 等权 logits | 拟合权重 logits | 校准概率混合 | 置信度门控 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 2 | 观察历史 | 79.966% | 78.474% | **79.795%** | 79.540% | 79.582% |
| 2 | 观察历史 + 全图 | 79.966% | 78.900% | 79.412% | **79.923%** | 79.668% |
| 4 | 观察历史 | 81.415% | 80.435% | 81.330% | 81.458% | **81.500%** |
| 4 | 观察历史 + 全图 | 81.415% | 80.094% | 81.117% | 81.287% | **81.330%** |

## 复现

本次使用 AES GPU 0、1（RTX A4500）、官方权重 SHA-256 `b7413f83fb5b99aeba76ff60c66c3049c6c4f4232c6f530e5e414ee214b2a316`、288×288 输入、64 张一批、PyTorch CUDA autocast。已有实验目录中的 `full-data` 包含图像、`validation-index.jsonl` 和冻结的 `full_seen.txt`。

```bash
.env/bin/python adann/collect_adaptive_readouts.py --data full-data --checkpoint AdaptiveNN_ckpt.pth --out runs/original-readouts --devices 2
.env/bin/python adann/evaluate_adaptive_readouts.py --phase fit --data full-data --cache runs/original-readouts --out runs/readout-fusion --manifest manifest.csv
.env/bin/python adann/evaluate_adaptive_readouts.py --phase evaluate --data full-data --cache runs/original-readouts --out runs/readout-fusion --manifest manifest.csv
.env/bin/python adann/adaptive_fused_inference.py --data full-data --checkpoint AdaptiveNN_ckpt.pth --frozen runs/readout-fusion/frozen.json --cache runs/original-readouts --out runs/readout-fusion/live-check.json
```

收集阶段用一条四次观察轨迹保存分类输出。两次观察的结果仅使用第二眼及以前的输出和已有的全图预测。实际推理入口 `adaptive_fused_inference.predict` 直接按需要的次数运行模型。192 张跨分片图像的实测中，真正运行两次得到的前缀分类输出与四次轨迹中的对应输出逐值一致，四个方案现场推理的 Top-1 与缓存评估完全一致。

[冻结方案和拟合参数](full-val-readout-fusion-aes/frozen.json) · [完整分组与配对指标](full-val-readout-fusion-aes/metrics.json) · [50,000 张逐图记录](full-val-readout-fusion-aes/predictions.csv.gz) · [现场推理检查](full-val-readout-fusion-aes/live-check.json) · [运行配置](full-val-readout-fusion-aes/config.json) · [独立复核](full-val-readout-fusion-aes/verified.json)

[收集代码](../../adann/collect_adaptive_readouts.py) · [拟合和评估代码](../../adann/evaluate_adaptive_readouts.py) · [现场推理入口](../../adann/adaptive_fused_inference.py)
