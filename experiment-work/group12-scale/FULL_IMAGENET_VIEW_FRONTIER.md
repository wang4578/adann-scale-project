# AdaptiveNN 多视角全量预算对照

## 实验口径

在同一批 ImageNet-1K 验证图像上，以官方四次观察原版 82.280% 和上一轮四次观察概率融合 82.484% 为参照。保持官方 AdaptiveNN-DeiT-S checkpoint、Actor 和局部 112×112 编码窗口。单视角试验继续改进分类融合。多视角试验让模型分别在原图及镜像上产生观察轨迹，再合并分类概率。

7,791 张此前用过的图按原有固定分割分别用于拟合（5,445 张）和筛选（2,346 张），筛选集按 Top-1 选出各预算的方案。其余 42,209 张用于验证冻结方案及与基线的逐图配对差值。完整验证集 50,000 张保留原有类分布。所有试验在 AES 的 RTX A4500 上使用同预处理和 FP16 前向。

## 单视角与镜像对照

| 方案 | 局部观察数 | 粗看 / 全图分支调用 | 全量 Top-1 | 全量 Top-5 | 42,209 张 Top-1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 官方原版 | 4 | 1 / 1 | 82.280% | 95.930% | 82.726% |
| 上一轮单视角概率门控 | 4 | 1 / 1 | 82.484% | 96.052% | 82.980% |
| 单视角概率与标准化 logits 混合 | 4 | 1 / 1 | 82.496% | 96.104% | 82.970% |
| 原图 1 次 + 镜像 3 次 | 4 | 2 / 2 | 82.090% | 96.074% | 82.570% |
| 原图 3 次 + 镜像 3 次 | 6 | 2 / 2 | 82.242% | 96.088% | 82.698% |
| 原图 4 次 + 镜像 4 次，末次 logits 等权 | 8 | 2 / 2 | 82.538% | 96.186% | 83.023% |
| 原图 4 次 + 镜像 4 次，校准概率融合 | 8 | 2 / 2 | **82.702%** | **96.236%** | **83.188%** |

单视角混合把温度校准的概率门控与标准化 logits 门控合并。它在全量比 82.484% 多判对 6 张，在未用于选型的 42,209 张上少判对 4 张，配对差值 −0.009 pp，95% 区间 [−0.050, +0.029] pp。继续采用 82.484% 作为单视角首选。

原图和镜像各四次时，两路共 12 个分类输出先各自做温度校准，再用开发数据拟合的固定权重混合概率。在全量上比上一轮多判对 109 张。在未用于拟合与筛选的图上提升 +0.208 pp，95% 区间 [+0.078, +0.335] pp。同样的两路四次前向，校准概率融合比只平均两路末次分数高 0.164 pp。合计 4 次和 6 次的双视角日程准确率下降，说明保留足够的单视角观察深度很重要。

运行时每个视角都会增加一次粗看、一次 160×160 全图分类和对应次数的局部观察。表内是实际执行次数，融合后处理另计，端到端延迟尚未测量。

## 增加更宽视野，扩展到 12 次和 16 次观察

原始预处理把短边缩放到 311，再中心裁剪到 288×288。较宽视野把短边直接缩放到 288，再中心裁剪到同样的尺寸，让模型看到更大比例的原图。三视角使用原图、原图镜像和较宽裁剪。四视角再加入较宽裁剪的镜像。每个视角仍运行四次 112×112 局部观察，并各计算一次粗看和 160×160 全图分类。

| 局部观察数 | 前向次数 | 融合 | 全量 Top-1 | 全量 Top-5 | 42,209 张 Top-1 |
| ---: | ---: | --- | ---: | ---: | ---: |
| 8 | 2 | 校准概率融合 | 82.702% | 96.236% | 83.188% |
| 12 | 3 | 末次 logits 等权 | 82.842% | 96.350% | 83.345% |
| 12 | 3 | 概率门控与标准化 logits 门控 | **82.914%** | **96.480%** | **83.402%** |
| 16 | 4 | 末次 logits 等权 | 82.936% | 96.368% | 83.444% |
| 16 | 4 | 概率门控与标准化 logits 门控 | **83.008%** | **96.486%** | **83.504%** |

四视角方案比原版高 **0.728 pp**，比上一轮四次观察的融合高 **0.524 pp**。逐图对比上一轮，改对 735 张、改错 473 张，净增 262 张，95% 区间 [+0.392, +0.660] pp。在 42,209 张独立检验图里，四视角相对上一轮提升 0.524 pp，95% 区间 [+0.377, +0.671] pp。相对原图和镜像各四次，四视角全量再提高 0.306 pp，95% 区间 [+0.192, +0.420] pp。从 12 次增至 16 次多出 0.094 pp（95% 区间 [+0.026, +0.164] pp），对应第四次前向的边际收益。

项目原有目标尺寸子集上，16 次融合的小目标 Top-1 为 69.078%（上一轮 68.174%），大目标为 84.682%（上一轮 84.408%）。这 3,665 张图属于此前使用的数据，分组结果以描述为主。12 和 16 次方案的现场检查分别覆盖 192 张图，预测与全量评估缓存一致。

```bash
.env/bin/python adann/collect_adaptive_readouts.py --data full-data --checkpoint AdaptiveNN_ckpt.pth --out runs/wide-readouts --devices 2 --resize-shorter 288
.env/bin/python adann/collect_adaptive_readouts.py --data full-data --checkpoint AdaptiveNN_ckpt.pth --out runs/wide-mirror-readouts --devices 2 --resize-shorter 288 --flip
.env/bin/python adann/evaluate_scale_views.py --phase fit --data full-data --caches runs/original-readouts runs/mirror-readouts runs/wide-readouts runs/wide-mirror-readouts --previous runs/readout-fusion/frozen.json --frontier runs/view-fusion/frozen.json --manifest manifest.csv --out runs/scale-view-fusion
.env/bin/python adann/evaluate_scale_views.py --phase evaluate --data full-data --caches runs/original-readouts runs/mirror-readouts runs/wide-readouts runs/wide-mirror-readouts --previous runs/readout-fusion/frozen.json --frontier runs/view-fusion/frozen.json --manifest manifest.csv --out runs/scale-view-fusion
```

[筛选结果与冻结方案](full-val-scale-views-aes/frozen.json) · [分组及配对指标](full-val-scale-views-aes/metrics.json) · [逐图结果](full-val-scale-views-aes/predictions.csv.gz) · [复核记录](full-val-scale-views-aes/verified.json) · [源码](../../adann/evaluate_scale_views.py)

## 按需计算镜像

原图先运行四次观察，得到上一轮融合结果。使用最高类别概率、前两名概率差、概率熵和末次局部预测与全图预测是否一致，估计额外镜像有多大收益。拟合标签是切换到双视角方案后分类对错的变化。只有估计收益超过阈值的图才运行镜像，再使用八次观察的校准概率融合。候选包括按概率差、按熵和按拟合收益做选择，分别在开发集上锁定两种调用率。

| 策略 | 全量镜像调用率 | 平均局部观察数 | 全量 Top-1 | 全量 Top-5 | 42,209 张 Top-1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 四次观察，上一轮融合 | 0% | 4.000 | 82.484% | 96.052% | 82.980% |
| 按需镜像，较低调用率 | 22.576% | **4.903** | **82.744%** | 96.148% | **83.205%** |
| 按需镜像，较高调用率 | 48.130% | 5.925 | 82.744% | 96.160% | 83.205% |
| 两视角都运行四次 | 100% | 8.000 | 82.702% | 96.236% | 83.188% |

较低调用率方案为 11,288 / 50,000 张图补跑镜像。相对上一轮四次方案，改对 438 张、改错 308 张，净增 130 张。未用于筛选的 42,209 张提高 0.225 pp，95% 区间 [+0.107, +0.340] pp。相对所有图都跑八次，该方案的全量 Top-1 点估计高 0.042 pp，区间 [−0.010, +0.094] pp，平均局部观察数少 38.7%。Top-5 在每张图都跑八次时更高。

实际推理入口 `predict_selective` 仅对被选中的子批次运行镜像。全量比较从已验证的单视角与双视角前向恢复每张图的决策。另用现场推理核对路由和预测。

```bash
.env/bin/python adann/evaluate_selective_views.py --phase fit --data full-data --original runs/original-readouts --mirror runs/mirror-readouts --previous runs/readout-fusion/frozen.json --frontier runs/view-fusion/frozen.json --manifest manifest.csv --out runs/selective-views
.env/bin/python adann/evaluate_selective_views.py --phase evaluate --data full-data --original runs/original-readouts --mirror runs/mirror-readouts --previous runs/readout-fusion/frozen.json --frontier runs/view-fusion/frozen.json --manifest manifest.csv --out runs/selective-views
```

[路由筛选记录和参数](full-val-selective-views-aes/frozen.json) · [分组指标](full-val-selective-views-aes/metrics.json) · [逐图路由](full-val-selective-views-aes/routes.csv.gz) · [独立复核](full-val-selective-views-aes/verified.json) · [现场推理检查](full-val-selective-views-aes/live-check.json) · [源码](../../adann/evaluate_selective_views.py)

### 按需镜像的实际全量推理

上表为缓存回放。在 192 张现场抽查中，较低调用率方案的路由完全一致，使用实际子批次时有 2 张分类不同。随后在 50,000 张上直接运行 `predict_selective`，每个原图批次跑一次原图前向，仅对被选入的子批次跑镜像前向。全量逐图核对后，镜像路由完全一致，210 张的 Top-1 类别有变化，净少判对 2 张。该方案实跑 **82.740% Top-1、96.140% Top-5**，共对 **11,288 张**图执行镜像，平均 **4.903 次局部观察和 1.226 次模型前向**。相对官方原版提高 **0.460 pp**，相对上一轮四次融合提高 **0.256 pp**。

在未用于本轮拟合与筛选的 42,209 张上，实跑 Top-1 为 **83.203%**，相对上一轮提高 **0.223 pp**，95% 区间 [+0.107, +0.338] pp。与无条件八次观察相比，全量 Top-1 点估计高 0.038 pp，95% 区间 [−0.032, +0.106] pp。平均局部观察数少 38.7%，Top-5 则低 0.096 pp。较高调用率方案保留为缓存试验。

```bash
.env/bin/python adann/evaluate_live_selective.py --data full-data --checkpoint AdaptiveNN_ckpt.pth --frozen runs/selective-views/frozen.json --comparisons runs/view-fusion/predictions.csv.gz --manifest manifest.csv --out runs/live-selective --devices 2
```

[实跑配置](full-val-live-selective-aes/config.json) · [实际全量和分组指标](full-val-live-selective-aes/metrics.json) · [实跑逐图预测和镜像决策](full-val-live-selective-aes/predictions.csv.gz) · [逐图复核](full-val-live-selective-aes/verified.json)

## 原图和镜像复现

```bash
.env/bin/python adann/collect_adaptive_readouts.py --data full-data --checkpoint AdaptiveNN_ckpt.pth --out runs/mirror-readouts --devices 2 --flip
.env/bin/python adann/evaluate_view_fusion.py --phase fit --data full-data --original runs/original-readouts --mirror runs/mirror-readouts --previous runs/readout-fusion/frozen.json --manifest manifest.csv --out runs/view-fusion
.env/bin/python adann/evaluate_view_fusion.py --phase evaluate --data full-data --original runs/original-readouts --mirror runs/mirror-readouts --previous runs/readout-fusion/frozen.json --manifest manifest.csv --out runs/view-fusion
.env/bin/python adann/verify_view_fusion.py --data full-data --checkpoint AdaptiveNN_ckpt.pth --original runs/original-readouts --mirror runs/mirror-readouts --frozen runs/view-fusion/frozen.json --out runs/view-fusion/live-check.json
```

[筛选结果与冻结方案](full-val-view-fusion-aes/frozen.json) · [分组及配对指标](full-val-view-fusion-aes/metrics.json) · [逐图结果](full-val-view-fusion-aes/predictions.csv.gz) · [复核记录](full-val-view-fusion-aes/verified.json) · [源码](../../adann/evaluate_view_fusion.py)
