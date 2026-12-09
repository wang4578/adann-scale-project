# AdaptiveNN 第二眼的覆盖感知选点实验

## 改动

原版 Actor 为每次观察直接给出一个窗口位置。第一版只在第二眼增加候选打分。候选包括原位置，以及上下左右各偏移约 35 像素的位置。超出图像边界时把窗口限制在图像内。候选评分用当前全局状态和窗口位置。覆盖版额外使用第一眼的覆盖记录，包括候选区域与第一眼的重合比例、未覆盖区域和已覆盖区域的特征摘要。实际推理只在分数过阈值时替换第二眼，且每次只编码一个 112×112 窗口。第三眼和第四眼依照更新后的状态由原 Actor 决定。

在 AES 的 0、1 号 RTX A4500 上，用官方 checkpoint 为 7,791 张此前使用过的开发图分别跑五种位置。用四眼后的真实类别对错变化或分类损失变化训练两个线性打分器。拟合集 5,445 张，筛选集 2,346 张。在 40 个配置中为每类 Actor 各锁定表现最好的规则。剩余 42,209 张仅用于本轮评估。所有全量方案均执行一次前向、四次局部观察。

## 全量结果

| 方案 | 末次分类 Top-1 | 融合 Top-1 | 融合 Top-5 | 42,209 张融合 Top-1 | 第二眼改位率 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 原版 Actor | 82.280% | 82.484% | 96.052% | 82.980% | 0% |
| 学习选点，使用状态特征 | 82.290% | 82.468% | 96.064% | 82.942% | 10.260% |
| 学习选点，加入覆盖记录 | 82.306% | 82.534% | 96.046% | 82.968% | 73.530% |

覆盖版相对原 Actor 改对 509 张、改错 484 张，全量融合 Top-1 净增 25 张，也就是 +0.050 个百分点。按类别配对的 95% 区间为 [−0.072, +0.166] 个百分点。42,209 张中改对 416 张、改错 421 张，净少 5 张，区间 [−0.148, +0.115] 个百分点。和无覆盖版相比，全量点估计高 +0.066 个百分点，95% 区间为 [−0.050, +0.178] 个百分点。两类打分器分别在开发集选择了最优的训练目标和阈值，无覆盖版用损失变化和约 10% 的改位目标，覆盖版用分类对错变化和约 75% 的改位目标。

原 Actor 的第二眼窗口与第一眼平均重合 6.054% 的面积。无覆盖版是 6.505%，覆盖版是 7.787%。本轮先验证使用覆盖信息能否改善分类，训练目标允许重复查看有用区域。实际策略增加了部分重合，没有呈现更强的空间探索。当前结果不足以证明覆盖记录带来稳定准确率收益。

逐图核对确认，两类 Actor 的第一眼位置和原始第二眼提案完全一致。保留原提案时，末次分类和融合的 Top-1 类别也均与原版一致。

在 1,106 张曾参与开发的小目标图上，覆盖版融合 Top-1 从 68.174% 到 68.626%，95% 配对区间为 [−0.580, +1.499] 个百分点。2,559 张大目标图由 84.408% 到 84.603%，区间 [−0.276, +0.672] 个百分点。

## 候选动作诊断

筛选图上原 Actor 做对 1,908 张。无覆盖与有覆盖的冻结方案分别做对 1,911 和 1,910 张。使用最少重叠的候选同样做对 1,910 张。若允许事后用正确答案给每张图挑选最佳候选，最多能额外救回 61 张，达到 83.930% 的筛选集 Top-1。这个上界量的是当前候选集合的纠错空间。实际的两个打分器只兑现了其中少量收益。四个固定偏移方向和均匀随机的对照记录在开发诊断文件里。

## 复现

```bash
.env/bin/python adann/evaluate_coverage_actor.py --phase collect --data full-data --checkpoint AdaptiveNN_ckpt.pth --fusion runs/readout-fusion/frozen.json --out runs/coverage-actor-repro --devices 2
.env/bin/python adann/evaluate_coverage_actor.py --phase fit --data full-data --checkpoint AdaptiveNN_ckpt.pth --fusion runs/readout-fusion/frozen.json --out runs/coverage-actor-repro
.env/bin/python adann/evaluate_coverage_actor.py --phase evaluate --data full-data --checkpoint AdaptiveNN_ckpt.pth --fusion runs/readout-fusion/frozen.json --prior runs/readout-fusion/predictions.csv.gz --manifest manifest.csv --out runs/coverage-actor-repro --devices 2
```

[选点实现](../../adann/coverage_actor.py) · [完整指标](full-val-coverage-actor-aes/metrics.json) · [50,000 张预测与坐标](full-val-coverage-actor-aes/predictions.csv.gz) · [冻结方案](full-val-coverage-actor-aes/frozen.json) · [开发集候选对照](full-val-coverage-actor-aes/development-controls.json) · [逐图复核](full-val-coverage-actor-aes/verified.json)
