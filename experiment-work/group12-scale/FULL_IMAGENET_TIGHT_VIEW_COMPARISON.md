# AdaptiveNN 紧裁剪与分尺度融合

以上一轮四视角的 83.008% Top-1 为参照，检验两种改动。第一种先融合相同尺度的原图与镜像，再融合不同尺度。第二种增加短边缩放到 352 后取 288×288 中心裁剪的视角，让输入里中心区域更大。已有视角的短边分别为 311 和 288。每次前向执行四次局部观察、一次粗看和一次全图分类。

在原有的 7,791 张开发图上拟合与选择，其中 5,445 张拟合、2,346 张按 Top-1 筛选。41 个配置覆盖分尺度等权、排名融合、三种幂次权重、按图调整尺度权重、平均末次局部分类分数，以及在上一轮结果上追加紧裁剪分数。每个预算组锁定一项后评估全量。其余 42,209 张没有用于本轮拟合与筛选。

| 方案 | 前向次数 | 局部观察 | 全量 Top-1 | 全量 Top-5 | 42,209 张 Top-1 | 全量 Top-1 相对 83.008% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 上一轮四视角融合 | 4 | 16 | 83.008% | 96.486% | 83.504% | 0 |
| 原四视角，先尺度内平均再跨尺度平均 | 4 | 16 | 83.014% | 96.388% | 83.541% | +0.006 pp |
| 用紧裁剪及其镜像替换宽视野，幂次融合 | 4 | 16 | 82.982% | 96.290% | 83.399% | −0.026 pp |
| 加一个紧裁剪，平均五路末次分数 | 5 | 20 | 83.038% | 96.448% | 83.511% | +0.030 pp |
| 加紧裁剪和其镜像，学习三个尺度权重 | 6 | 24 | **83.074%** | 96.428% | 83.520% | +0.066 pp |

六视角方案相对上一轮改对 537 张、改错 504 张，全量净增 33 张。类别聚类配对 bootstrap 的 95% 区间是 [−0.058, +0.190] 个百分点。在 42,209 张上净增 7 张，区间 [−0.121, +0.153] 个百分点。六视角只平均末次分类分数的对照为 83.066% Top-1 和 96.436% Top-5。16 次同预算试验的全量差值区间为 [−0.078, +0.092] 个百分点，紧裁剪替换宽视野的区间为 [−0.170, +0.112] 个百分点。

83.074% 是本轮最高的全量点估计。以现有的逐图比较，六视角多用了两次前向，Top-1 的收益区间仍包含零，Top-5 低 0.058 个百分点。上一轮的四视角方案仍是这组对照中开销和两项准确率之间较稳妥的选择。

在已有的 1,106 张小目标图上，同预算紧裁剪方案从 69.078% 到 70.705%，净多判对 18 张，配对 95% 区间 [+0.400, +2.909] pp。2,559 张大目标的差值为 +0.195 pp，区间 [−0.321, +0.725] pp。这两个子集的图像均出现在此前的开发数据中，独立小目标评估仍待验证。

## 复现

在已有四个视角的缓存和冻结参数上，先收集紧裁剪和它的镜像。AES 实测使用此前分配的 0、1 号 RTX A4500。

```bash
.env/bin/python adann/collect_adaptive_readouts.py --data full-data --checkpoint AdaptiveNN_ckpt.pth --out runs/tight-readouts --devices 2 --resize-shorter 352
.env/bin/python adann/collect_adaptive_readouts.py --data full-data --checkpoint AdaptiveNN_ckpt.pth --out runs/tight-mirror-readouts --devices 2 --resize-shorter 352 --flip
.env/bin/python adann/evaluate_tight_views.py --phase fit --data full-data --caches runs/original-readouts runs/mirror-readouts runs/wide-readouts runs/wide-mirror-readouts runs/tight-readouts runs/tight-mirror-readouts --single runs/readout-fusion/frozen.json --prior runs/scale-view-fusion/frozen.json --manifest manifest.csv --out runs/tight-views-final
.env/bin/python adann/evaluate_tight_views.py --phase evaluate --data full-data --caches runs/original-readouts runs/mirror-readouts runs/wide-readouts runs/wide-mirror-readouts runs/tight-readouts runs/tight-mirror-readouts --single runs/readout-fusion/frozen.json --prior runs/scale-view-fusion/frozen.json --manifest manifest.csv --out runs/tight-views-final
```

[冻结方案与全部开发集试验](full-val-tight-views-aes/frozen.json) · [完整分组和配对统计](full-val-tight-views-aes/metrics.json) · [全量逐图预测](full-val-tight-views-aes/predictions.csv.gz) · [现场推理](full-val-tight-views-aes/live-check.json) · [独立复核](full-val-tight-views-aes/verified.json) · [评估源码](../../adann/evaluate_tight_views.py)
