# AdaptiveNN 架构实验

把一次 AdaptiveNN 前向、四次 112×112 局部观察的融合结果作为主对照。原版末次分类为 82.280% Top-1，单视角分类融合为 82.484%，四视角教师为 83.008%。同一个 checkpoint 用于所有方案。普通 ImageNet-1K 验证集的 5,445 张用于拟合，2,346 张用于锁定候选，另有 42,209 张仅用于本轮评估。预先设置的达标条件是 50,000 张 Top-1 相对 82.484% 提高至少 0.30 个百分点，且 42,209 张上的类别配对 95% 区间下界大于零。

## 第一轮实测

| 改动 | 50,000 张 Top-1 | Top-5 | 42,209 张 Top-1 | 全量相对单视角基线 |
| --- | ---: | ---: | ---: | ---: |
| 单视角融合基线 | 82.484% | 96.052% | 82.980% | 0.000 pp |
| 第四次回写统一调权 | 82.496% | 96.056% | 82.987% | +0.012 pp |
| 第四次回写用状态与增量门控 | 82.504% | 96.070% | 82.984% | +0.020 pp |
| 将四次观察的记忆先聚合 | 82.522% | 96.084% | 82.966% | +0.038 pp |
| 分别保存局部记忆并保留相对次序 | 82.550% | 96.044% | 83.004% | +0.066 pp |
| 分别保存局部记忆并添加绝对坐标 | 82.484% | 96.052% | 82.944% | +0.000 pp |
| 蒸馏同结构学生仅用真值 | 82.454% | 96.126% | 82.878% | −0.030 pp |
| 学习四视角教师概率的学生 | 82.544% | 96.168% | 83.006% | +0.060 pp |
| 四视角教师，四次前向 | 83.008% | 96.486% | 83.504% | +0.524 pp |

门控用同一份第四眼局部特征和回写增量，比较原更新、常数调权和数据决定的门控。单独修改第四眼使后续选点无需改变，可回放进行消融。独立记忆为每一眼保留 2×2 个编码特征，通过原有 focus classifier 的权重映射到类别空间，再由轻量注意力产生分类补充。蒸馏训练小型类别共享残差，学生在推理时使用一次前向已有的六个分类输出。四视角教师只在训练端提供软目标。

每个候选从 192 张真实前向图像上核对了预测。七组候选的 Top-1 与缓存评估一致。固定观察预算未计作实测延迟。各方向的增幅在 42,209 张的配对区间均涵盖零，因此继续迭代。

[门控指标](full-val-architecture-aes/gate/metrics.json) · [独立记忆指标](full-val-architecture-aes/memory/metrics.json) · [蒸馏指标](full-val-architecture-aes/distill/metrics.json) · [真实推理复核](full-val-architecture-aes/live.json)

## 第二轮

增加来自 ImageNetV2 的隔离训练样本。以文件哈希和同类图的感知哈希核查与原验证集的重复。每类按图像 SHA-256 排序，保留末尾两张做额外复核，其余用于拟合。原验证集的评估分割保持冻结。 [ImageNetV2 官方数据说明](https://github.com/modestyachts/ImageNetV2)

| 改动 | 50,000 张 Top-1 | Top-5 | 相对基线 | 42,209 张配对 95% 区间 |
| --- | ---: | ---: | ---: | ---: |
| 放大教师在纠错样本上的训练权重 | 82.508% | 96.122% | +0.024 pp | [−0.173, +0.140] pp |
| 独立局部记忆，保持冻结的局部编码尺度 | 82.526% | 96.126% | +0.042 pp | [−0.019, +0.071] pp |
| 独立局部记忆，训练低秩特征适配 | 82.562% | 96.150% | +0.078 pp | [+0.012, +0.116] pp |
| 最终状态读出，仅训练类别偏置 | 82.490% | 96.052% | +0.006 pp | [−0.007, +0.019] pp |
| 最终状态读出，训练空间注意力或低秩适配 | 82.534% | 96.054% | +0.050 pp | [+0.009, +0.066] pp |

能估计出两个稳定方向的小幅收益。局部特征适配在未参与本轮拟合与筛选的样本上净多判对 26 张，最终状态读出净多判对 16 张。当前全量增幅仍低于预设的 0.30 个百分点。固定幅度的类别偏置和较大的教师纠错权重没有提高选中的方案。

[纠错加权](full-val-architecture-aes/targeted/metrics.json) · [局部特征适配](full-val-architecture-aes/embedding/metrics.json) · [最终状态读出](full-val-architecture-aes/state/metrics.json) · [额外训练数据去重记录](full-val-architecture-aes/v2-deduplication.json)

## 第三轮

| 改动 | 50,000 张 Top-1 | Top-5 | 相对基线 | 42,209 张配对 95% 区间 |
| --- | ---: | ---: | ---: | ---: |
| 四次回写均由共享门控调节 | 82.632% | 96.100% | +0.148 pp | [−0.064, +0.241] pp |
| 保存全图空间特征，由第四眼的状态读取 | 82.496% | 96.090% | +0.012 pp | [−0.059, +0.014] pp |
| 全图分支固定改用 224×224 | 82.540% | 96.072% | +0.056 pp | [−0.040, +0.137] pp |
| 按预算为全图分支选择 128×128 或 224×224 | 82.542% | 95.900% | +0.058 pp | [−0.076, +0.105] pp |

四眼共享门控读取当前 7×7 状态和新观察的回写增量，再决定每个位置接收多少新信息。由于状态会反馈给选点网络，修改第一眼后就能改变后续观察。完整前向相对融合基线纠正 593 张、回退 519 张，净增 74 张。在未用于该轮拟合和选择的 42,209 张上，纠正 469 张、回退 432 张。全图空间记忆复用了既有 160×160 分支的特征，其配对结果与零相容。

全图分辨率仅修改独立的全图分支。固定 224×224 使用该分支原预算约 2.038 倍的估算乘加量。预算约束方案有 37,500 张取 128×128、12,500 张取 224×224，全图分支的估算乘加量为主对照的 0.982 倍。四次局部观察保持 112×112。实测 Top-5 回退了 0.152 个百分点。

[四眼回写](full-val-architecture-aes/recurrent/metrics.json) · [全图空间记忆](full-val-architecture-aes/cross/metrics.json) · [全图分辨率](full-val-architecture-aes/resolution/metrics.json)

## 第四轮

| 改动 | 50,000 张 Top-1 | Top-5 | 相对基线 | 42,209 张配对 95% 区间 |
| --- | ---: | ---: | ---: | ---: |
| 四眼门控回写后读取独立局部记忆 | 82.656% | 96.216% | +0.172 pp | [−0.040, +0.263] pp |
| 用第一眼的证据决定是否启用门控回写 | 82.624% | 96.094% | +0.140 pp | [−0.069, +0.233] pp |
| 保持原观察路径，组合四种分类证据 | 82.590% | 96.286% | +0.106 pp | [−0.073, +0.124] pp |

门控与记忆联用时，训练得到的记忆读出在局部回写状态之外补充分类证据。锁定候选之前的 2,346 张上，组合比单独门控多判对 2 张。50,000 张中，组合相对单视角主对照纠正 601 张、回退 515 张，净增 86 张。Top-5 净增 82 张，在 42,209 张上的配对区间为 [+0.028, +0.190] 个百分点。主指标 Top-1 在该子集上的区间仍含零。

条件回写利用粗看、全图分支和第一眼的预测证据选择是否改变更新规则。它为 34,695 张图像启用四眼门控。单次前向的分类与事后依据相同选择从两条各自完整运行的路径取结果完全一致。条件选择未超过始终启用四眼门控的 82.632%。

[联合读出](full-val-architecture-aes/native-joint/metrics.json) · [条件回写](full-val-architecture-aes/conditional/metrics.json) · [多个分类读出](full-val-architecture-aes/composite/metrics.json)

## 局部编码与选点的蒸馏实验设置

四视角教师另用于训练局部编码器末四个 Transformer 块以及最后两次观察的分类层。每个受训线性层学习低秩权重增量，评估时将增量并回原权重。单视角评估和原版一样保留四次局部观察、原始线性层的数目及矩阵形状。从四视角蒸馏权重继续训练的两组使用相同的采样、训练步数和镜像增强，一组继续沿用四视角教师，另一组混合四视角教师和 EfficientNetV2-L 的输出。额外教师仅为 13,445 张训练图生成软目标，候选锁定仍使用同样的 2,346 张开发图。[Torchvision 官方 EfficientNetV2-L 权重](https://docs.pytorch.org/vision/0.29/models/generated/torchvision.models.efficientnet_v2_l.html)

选点训练保留第一、二次观察，在第三、四次根据当前状态、原 Actor 提议位置以及已经观察过的位置预测一个小偏移。训练时让损失通过图像裁剪和特征采样反馈到偏移网络。每次仍只裁剪并编码一个窗口。选点、门控与记忆、编码器权重合并也可在同一条前向中组合，用开发数据从包含消融对照的配置中锁定方案。

| 改动 | 50,000 张 Top-1 | Top-5 | 相对基线 | 42,209 张配对 95% 区间 |
| --- | ---: | ---: | ---: | ---: |
| 四视角教师蒸馏末四个局部编码块 | 82.784% | 96.232% | +0.300 pp | [−0.036, +0.275] pp |
| 保持四视角教师，继续蒸馏并加入训练镜像 | 82.746% | 96.224% | +0.262 pp | [−0.040, +0.239] pp |
| 同样继续训练，将四视角教师和 EfficientNetV2-L 混合 | 82.718% | 96.264% | +0.234 pp | [−0.195, +0.203] pp |
| 用蒸馏损失微调第三、四眼位置 | 82.486% | 96.076% | +0.002 pp | [−0.099, +0.099] pp |

蒸馏编码器在全量相对单视角对照纠正 664 张、回退 514 张，净增 150 张。42,209 张中纠正 500 张、回退 449 张，净增 51 张。选点模型实际在第三、四眼平均移动 0.824 和 0.793 个源像素，收益与零相容。

在 AES 上比较四种编码器权重、两种回写设置和两种选点设置组成的 16 个配置。2,346 张开发图上的胜出组合保留原编码器和原选点，启用四眼门控与独立记忆。在 50,000 张上复跑仍得到 82.656% Top-1 和 96.216% Top-5。AES 的蒸馏、选点和组合逐图文件保存在对应的 `runs/architecture-*/predictions.csv.gz`。

另为后续训练准备了两份官方 ImageNetV2 归档。保留原来的 2,000 张隔离样本，过滤与 ImageNet-1K 验证集、隔离样本和已纳入图像重复或感知近似的候选。最终训练池包含 8,000 张 MatchedFrequency 和 6,812 张 Threshold0.7。[归档与去重记录](architecture-training-pool/deduplication.json) · [ImageNetV2 官方归档](https://huggingface.co/datasets/vaishaal/ImageNetV2/tree/main)

## RTX 4060 Ti 同卡复验

| 方法 | 50,000 张 Top-1 | Top-5 | 相对同卡基线 | 42,209 张配对 95% 区间 |
| --- | ---: | ---: | ---: | ---: |
| 原版第四眼分类 | 82.286% | 95.898% | −0.224 pp | [−0.383, −0.142] pp |
| 单视角分类融合 | 82.510% | 96.048% | 0.000 pp | — |
| 四眼门控回写 | 82.676% | 96.112% | +0.166 pp | [+0.007, +0.302] pp |
| 四眼门控回写与独立局部记忆 | 82.716% | 96.220% | +0.206 pp | [+0.052, +0.350] pp |

沿用在 AES 上锁定的权重和规则，在本机同一批图像上重新计算基线与候选。在 42,209 张子集，组合纠正 495 张、回退 409 张，净增 86 张。两台设备的基线 Top-1 排名有 672 张不同，因此配对差值以每台设备各自实跑的基线为参照。[本机指标](full-val-architecture-aes/local-hardware/metrics.json) · [逐图配对复核](full-val-architecture-aes/local-hardware/verified.json)

仅用 14,812 张隔离训练池图像训练局部编码器的低秩增量，开发子集用来锁定第一轮 0.6 的合并强度。全量 Top-1 为 82.590%，Top-5 为 96.150%，相对本机基线提高 0.080 个百分点。42,209 张上的提升为 0.088 个百分点，配对区间 [−0.081, +0.250]。图像训练来源之一的 MatchedFrequency 继续保留 2,000 张单独备用。[训练池结果](full-val-architecture-aes/training-pool/metrics.json)

## 替换全图编码分支

AdaptiveNN 原本在四次局部观察之外，用共享的局部 Transformer 权重另外编码一张 160×160 全图。新方案保留一次粗看和四次局部观察，把这条全图分支换成 320×320 的 MobileNetV4-Hybrid Medium。新分支输入沿用原裁剪比例，裁剪前短边从 311 按比例换算到 346。新分支估算为 2.023 GMAC，原全图分支估算为 2.245 GMAC。MobileNetV4 另有 11,074,648 个预训练参数。[预训练模型及其来源](https://huggingface.co/timm/mobilenetv4_hybrid_medium.ix_e550_r256_in1k) · [权重哈希与运算量](mobile-global-model/export.json)

在相同回写设置下，四张真实图像上原图粗看与每次局部观察的 logits 和替换前逐项一致。开发数据拟合分类融合的权重，并锁定回写规则和融合选项。全量按同一批图同时检查单用 MobileNetV4、单用 AdaptiveNN 局部路径、联合使用两条分支，以及本机原版与原单视角融合。

### 50,000 张完整验证结果

| 同卡方案 | Top-1 | Top-5 | Top-1 相对单视角基线 |
| --- | ---: | ---: | ---: |
| 原版第四眼分类 | 82.286% | 95.898% | −0.224 pp |
| 原单视角融合 | 82.510% | 96.048% | 0.000 pp |
| 门控回写与独立局部记忆 | 82.716% | 96.220% | +0.206 pp |
| MobileNetV4 全图分类 | 82.290% | 96.274% | −0.220 pp |
| 仅使用门控回写后的局部分类 | 82.422% | 96.152% | −0.088 pp |
| MobileNetV4 全图与门控回写局部证据融合 | **83.616%** | **96.748%** | **+1.106 pp** |

锁定的联合方案用各预测的最大概率、前两名分差、熵以及预测是否与第四眼一致来分配融合权重。相对同机基线，全量 Top-1 纠正 1,317 张、回退 764 张，净增 553 张。配对 95% 区间为 [+0.924, +1.286] 个百分点。42,209 张上净增 423 张，提升 1.002 个百分点，配对区间 [+0.806, +1.197]。Top-5 全量提升 0.700 个百分点。项目已有的 1,106 张小目标子集提升 3.074 个百分点，2,559 张大目标子集提升 1.055 个百分点。

联合方案在 50,000 张上的 Top-1 比同机原版高 1.330 个百分点，比此前在 AES 实测的四视角 83.008% 高 0.608 个百分点。同机的两个单路对照均低于联合方案。最终实跑每张只调用一次 MobileNetV4 全图分支，并完成四次 AdaptiveNN 局部观察。[最终指标](full-val-architecture-aes/mobile-global/metrics.json) · [已锁定的融合规则](full-val-architecture-aes/mobile-global/mobile-frozen.json) · [50,000 张逐图核对](full-val-architecture-aes/mobile-global/verified.json)

以 AES 单视角融合的 82.484% 补充对照，全量 Top-1 提高 1.132 个百分点，42,209 张上提高 1.009 个百分点，配对区间 [+0.806, +1.205]。主要对照继续采用同机实跑基线。[与 AES 的补充对照](full-val-architecture-aes/mobile-global/aes-reference.json)

### 2,000 张 ImageNetV2 隔离保留集

| 同卡方案 | Top-1 | Top-5 |
| --- | ---: | ---: |
| 原单视角融合 | 71.45% | 90.00% |
| MobileNetV4 全图分类 | 71.85% | 90.20% |
| MobileNetV4 全图与门控回写局部证据融合 | **73.35%** | **90.60%** |

融合规则和模型参数沿用 ImageNet 全量评估前锁定的版本。联合方案相对单视角基线纠正 72 张、回退 34 张，Top-1 提高 1.90 个百分点，配对区间 [+0.90, +2.90] 个百分点。[保留集结果](full-val-architecture-aes/mobile-reserve/metrics.json) · [保留集逐图核对](full-val-architecture-aes/mobile-reserve/verified.json)

## 复现入口

使用原始 AdaptiveNN 权重和相同的 ImageNet 路径索引，按脚本的 `--help` 指定缓存和快照路径。训练使用开发数据，保存冻结快照后再运行评估。每个全量预测表随评估指标保存 SHA-256，可用 `verify_architecture_tables.py` 对照原版、融合和四视角的逐图排序并重算配对区间。

| 实验 | 入口 |
| --- | --- |
| 基线和每眼中间状态的提取 | `collect_architecture_trace.py` |
| 第四眼门控回写 | `train_architecture_gate.py` |
| 空间和时间独立记忆 | `train_architecture_memory.py` |
| 四视角教师监督分类残差 | `distill_architecture_readout.py` |
| 局部记忆特征适配 | `train_architecture_memory_embedding.py` |
| 已有全图特征的空间记忆 | `train_global_architecture_memory.py` |
| 四次共享门控回写 | `train_native_recurrent_architecture.py` |
| 四次共享门控联用独立记忆 | `evaluate_native_joint_architecture.py` |
| 第一眼决定是否使用门控回写 | `route_native_architecture.py` |
| 全图分支固定与预算约束分辨率 | `evaluate_branch_resolution.py` |
| 固定原前向的多个分类读出组合 | `compose_architecture_readout.py` |
| 低秩蒸馏更新局部编码器并合并到原权重 | `train_merged_distillation.py` |
| 用强教师分配软目标 | `collect_external_teacher.py` |
| 用同口径对照继续蒸馏 | `train_merged_teacher_adaptation.py` |
| 分类损失直接更新第三、四眼的位置 | `train_distilled_observation_policy.py` |
| 选点、回写、记忆和编码器联合评估 | `evaluate_architecture_stack.py` |
| ImageNetV2 扩展池去重及保留样本的划分 | `prepare_image_training_pool.py` |
| A4500 方案在本机 RTX 4060 Ti 上的配对前向 | `verify_architecture_hardware.py` |
| 仅用隔离扩展池训练可合并的编码器蒸馏 | `train_pool_encoder.py` |
| MobileNetV4 权重导出与全图分支替换 | `prepare_mobile_global.py` · `evaluate_mobile_global.py` |
| 冻结的全图替换方案在 ImageNetV2 隔离保留集验证 | `verify_mobile_global_reserve.py` |

在 AES 的项目根目录可复现四视角教师向局部编码器的蒸馏。四份读出缓存依次为原图、镜像、宽视野和宽视野镜像。复跑训练时指定新的输出目录即可保留已冻结的原结果。

```bash
config=(
  --data full-data
  --extra runs/architecture-v2
  --checkpoint AdaptiveNN_ckpt.pth
  --single runs/readout-fusion/frozen.json
  --teacher runs/scale-view-fusion/frozen.json
  --comparisons runs/scale-view-fusion/predictions.csv.gz
  --manifest manifest.csv
  --caches runs/original-readouts runs/mirror-readouts runs/wide-readouts runs/wide-mirror-readouts
  --out runs/architecture-merged-reproduction
)
.env/bin/python -u adann/train_merged_distillation.py --phase fit "${config[@]}"
.env/bin/python -u adann/train_merged_distillation.py --phase evaluate "${config[@]}"
```

评估共享原模型一次前向、四次局部观察和一条全图分支。用同一批样本比较两条预测时，逐图统计纠正和回退，并按 ImageNet 类别分层计算配对区间。

本机全图分支替换以 `mobile-global-model/global-mobile.pt` 和它的哈希记录 `export.json` 为输入。若要重新拟合融合规则并评估，可从项目根目录执行以下命令。

```powershell
$base = 'experiment-work/group12-scale'
$config = @(
    '--data', 'data/imagenet',
    '--index', "$base/full-aes-package/validation-index.jsonl",
    '--seen', "$base/full-aes-package/full_seen.txt",
    '--checkpoint', 'AdaptiveNN_ckpt.pth',
    '--recurrent', "$base/full-val-architecture-aes/recurrent/recurrent-frozen.pt",
    '--mobile', "$base/mobile-global-model",
    '--hardware', "$base/full-val-architecture-aes/local-hardware",
    '--manifest', "$base/manifest.csv",
    '--out', "$base/full-val-architecture-aes/mobile-global-reproduction",
    '--field', 'matched',
    '--batch-size', '40'
)
& .\.venv\Scripts\python.exe -u adann-scale-project/adann/evaluate_mobile_global.py --phase fit @config
& .\.venv\Scripts\python.exe -u adann-scale-project/adann/evaluate_mobile_global.py --phase evaluate @config
```

## 联合架构的开发集明细

交接报告生成后从 AES 取回了 [冻结配置](full-val-architecture-aes/stack/stack-frozen.json)。16 个候选在相同的 2,346 张开发图上比较，胜出者用原编码器、门控回写加记忆及原选点。附有 [胜出配置的全量指标](full-val-architecture-aes/stack/metrics.json)。

| 编码器 | 门控回写及独立记忆 | 蒸馏选点 | 开发 Top-1 | 开发 Top-5 |
| --- | --- | --- | ---: | ---: |
| 原局部编码器 | 原版 | 原版 | 81.330% | 95.695% |
| 原局部编码器 | 原版 | 启用 | 81.330% | 95.652% |
| 原局部编码器 | 启用 | 原版 | 81.969% | 95.951% |
| 原局部编码器 | 启用 | 启用 | 81.714% | 95.865% |
| 四视角蒸馏 | 原版 | 原版 | 81.799% | 95.610% |
| 四视角蒸馏 | 原版 | 启用 | 81.714% | 95.567% |
| 四视角蒸馏 | 启用 | 原版 | 81.202% | 95.439% |
| 四视角蒸馏 | 启用 | 启用 | 81.287% | 95.567% |
| multi_teacher | 原版 | 原版 | 81.799% | 95.567% |
| multi_teacher | 原版 | 启用 | 81.458% | 95.567% |
| multi_teacher | 启用 | 原版 | 81.032% | 95.439% |
| multi_teacher | 启用 | 启用 | 80.904% | 95.610% |
| 继续四视角蒸馏 | 原版 | 原版 | 81.841% | 95.567% |
| 继续四视角蒸馏 | 原版 | 启用 | 81.671% | 95.567% |
| 继续四视角蒸馏 | 启用 | 原版 | 81.287% | 95.482% |
| 继续四视角蒸馏 | 启用 | 启用 | 81.202% | 95.610% |

## 补齐的训练和全量结果归档

交接报告写完后，从 AES 恢复了如下训练配置及逐图全量证据。每份逐图表的 SHA-256 已与对应指标文件核对。

| 路线 | 冻结配置 | 全量指标与逐图预测 |
| --- | --- | --- |
| 第三、四眼选点蒸馏 | [冻结规则或权重](full-val-architecture-aes/actor/policy-frozen.pt) | [指标](full-val-architecture-aes/actor/metrics.json) · [预测](full-val-architecture-aes/actor/predictions.csv.gz) |
| 四视角蒸馏编码器 | [冻结规则或权重](full-val-architecture-aes/merged-distill/merged-frozen.pt) | [指标](full-val-architecture-aes/merged-distill/metrics.json) · [预测](full-val-architecture-aes/merged-distill/predictions.csv.gz) |
| 原教师继续蒸馏 | [冻结规则或权重](full-val-architecture-aes/merged-continued/merged-frozen.pt) | [指标](full-val-architecture-aes/merged-continued/metrics.json) · [预测](full-val-architecture-aes/merged-continued/predictions.csv.gz) |
| 混合外部教师 | [冻结规则或权重](full-val-architecture-aes/merged-teacher/merged-frozen.pt) | [指标](full-val-architecture-aes/merged-teacher/metrics.json) · [预测](full-val-architecture-aes/merged-teacher/predictions.csv.gz) |
| 回写、记忆、选点和编码器组合 | [冻结规则或权重](full-val-architecture-aes/stack/stack-frozen.json) | [指标](full-val-architecture-aes/stack/metrics.json) · [预测](full-val-architecture-aes/stack/predictions.csv.gz) |
