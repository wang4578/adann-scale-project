# AdaptiveNN 实验复现

## 数据和权重

- `datasets/imagenet-scale-5-90/` 是队友维护的数据集入口。发布版包含 3,665 张图，训练／校准／测试划分见 [split.csv](../experiment-work/group12-scale/ucr-aes-2gpu/split.csv)，其余 71 张曾用于早期实验。
- `experiment-work/group12-scale/manifest.csv` 保存实验引用的原始清单字节。它与 GitHub 发布清单的 Git 对象一致，SHA-256 为 `9534066734e21b61a972c5066d7e7ec5522748f783959ba9dcbb1f4c3d8e49c7`。同目录的 `full-aes-package/` 保存全量索引和开发图列表。
- AdaptiveNN 官方权重 SHA-256 为 `b7413f83fb5b99aeba76ff60c66c3049c6c4f4232c6f530e5e414ee214b2a316`。下载见 [原作者说明](../adann/README.md)。MobileNetV4 的来源和导出哈希见 [export.json](../experiment-work/group12-scale/mobile-global-model/export.json)。全量原始图像、ImageNetV2 归档和大型预训练权重使用原发布渠道。
- `full-validation-manifest.json` 记录初次论文复现的 14 个 Parquet 分片及哈希。训练适配器、校准结果和完整分类读出配置随实验结果保存。

## 运行入口

Python 3.12 的 CUDA 复现环境见 [full-validation-requirements.txt](../full-validation-requirements.txt)。在仓库根目录运行。原始论文复现读取官方权重和根目录数据清单，默认使用本项目的 `adann/`。如需使用独立的官方原版代码，将 `ADAPTIVE_OFFICIAL_SRC` 指向原版检出路径。Windows 的现有入口为 `运行baseline.ps1` 和 `继续全量验证.ps1`。

```bash
python -m unittest discover -s adann/tests
python evaluate_full_validation.py
```

全量架构脚本使用按归档索引组织的 `full-data/validation-index.jsonl`、`full-data/full_seen.txt` 和 `full-data/images/`。图像文件名与索引一致。用 [full-aes-package](../experiment-work/group12-scale/full-aes-package/) 中的原始索引和样本划分建立这个目录。

旧版窗口扫查可直接调用下面的入口，或用 `bash experiment-work/group12-scale/run_scale_server.sh` 下载并校验子集和权重后执行同一入口。共享机器上用 `CUDA_VISIBLE_DEVICES` 指定空闲卡。

```bash
results=experiment-work/group12-scale
python adann/evaluate_learned_scale.py \
  --data scale-data --checkpoint AdaptiveNN_ckpt.pth \
  --labels "$results/validation_synset_labels.txt" \
  --prior "$results/prior-pilot.txt" --out runs/scale-sweep \
  --sweep --fine-sweep
```

全量逐眼窗口由 `evaluate_adaptive_windows.py` 生成反事实训练输出，再用 `evaluate_window_selector_mlp.py` 拟合、选型并评分。队友子集的运行入口是 `evaluate_team_window_mlp.py`，依次使用 `collect`、`train`、`pilot`、`select`、`test`、`summarize`。单卡时所有阶段传入 `--parts 1`；多卡计算阶段按 `--part` 分片，汇总阶段使用相同的 `--parts`。

```bash
results=experiment-work/group12-scale
for phase in collect train pilot select test summarize; do
  python adann/evaluate_team_window_mlp.py \
    --phase "$phase" --parts 1 --data full-data \
    --checkpoint AdaptiveNN_ckpt.pth --manifest "$results/manifest.csv" \
    --split "$results/ucr-aes-2gpu/split.csv" --out runs/team-window
done
```

队友子集仅需将发布的 3,665 张图放入 `full-data/images/`，全量索引仍使用已归档的一份。

最终架构的导出环境使用 PyPI 的 `timm==1.0.24` 和 `safetensors`。按 `mobile-global-model/source.json` 的固定 revision 下载 `model.safetensors`，与原配置放在同一目录，再用 `prepare_mobile_global.py --model-dir <目录>` 导出 MobileNetV4 权重，使用 `evaluate_mobile_global.py` 拟合并评估，使用 `verify_mobile_global_reserve.py` 查验 ImageNetV2 保留集。每轮配置和匹配的训练、评估命令见 [完整架构记录](../experiment-work/group12-scale/FULL_IMAGENET_ARCHITECTURE_EXPERIMENTS.md)。最终 83.616% 对比同机的 82.510%，观察预算为四次局部编码加一次独立的全图编码。

## 结果位置

| 实验 | 指标与逐图证据 |
| --- | --- |
| 论文公开权重全量复现 | [results-full-imagenet](../results-full-imagenet/) |
| 600 张早期窗口试验 | [RGB 试验](../experiments/rgb_scale_pilot/) 和 [固定窗消融](../experiments/fixed_scale_ablation/) |
| 762 张旧尺度组及独立缩窗复验 | [AES 尺度记录](../experiment-work/group12-scale/AES_SCALE_RESULTS.md) 和 [全量对照](../experiment-work/group12-scale/FULL_IMAGENET_COMPARISON.md) |
| 连续边长、岭回归、MLP、队友子集复验 | [adaptive-windows-aes-dec09](../experiment-work/group12-scale/adaptive-windows-aes-dec09/) |
| 原路径分类融合、双路与四路视角、按需镜像、紧裁剪 | [分类融合](../experiment-work/group12-scale/FULL_IMAGENET_READOUT_FUSION.md)、[多视角](../experiment-work/group12-scale/FULL_IMAGENET_VIEW_FRONTIER.md) 和 [紧裁剪](../experiment-work/group12-scale/FULL_IMAGENET_TIGHT_VIEW_COMPARISON.md) |
| 覆盖感知选点、回写、记忆、蒸馏和全图分支 | [选点](../experiment-work/group12-scale/FULL_IMAGENET_COVERAGE_ACTOR.md) 和 [架构对照](../experiment-work/group12-scale/FULL_IMAGENET_ARCHITECTURE_EXPERIMENTS.md) |

已归档的逐图文件与权重、冻结配置和校验记录放在对应实验目录。部分 AES 逐图文件目前只有指标、配置和校验摘要，远端 SSH 握手超时，详见 [逐眼窗口存档](../experiment-work/group12-scale/WINDOW_RESULT_ARCHIVE.md)。反事实中间特征、原图及大模型权重可按上述入口重建。
