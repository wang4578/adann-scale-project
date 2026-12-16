# AdaptiveNN 局部窗口尺度 PPO 实验

[结果与解读](结果.md) · [策略和训练](scale_ppo.py) · [逐图统计](summarize_scale.py) · [动态尺度对照](mean_control.py)

## 问题与对照

在原版四步 AdaptiveNN 上，给 PPO 增加一个连续的正方形边长动作，能否比同样续训、只预测位置的策略提高第四步分类 Top-1？

| 运行名 | 位置策略 | 窗口边长 |
|---|---|---|
| original | 官方权重 | 112 |
| fixed | 只训位置和价值，含策略归一化 | 112 |
| joint | 同时训位置、尺度和价值，含策略归一化 | 每图每步单独预测 |
| forced112 | 使用 joint 权重 | 推理时固定为 112 |
| average | 使用 joint 权重 | 每步使用该种子在 8,000 张训练图上预测的平均边长 |

主比较为 joint 减 fixed。forced112 检查同一权重下启用尺度输出的效果。看到 V2 初步结果后补做 average，检查逐图调整相比统一放大有没有增益。两项干预均从第一步开始执行，后续状态和位置自然变化，不能理解为固定整条轨迹只替换像素。没有用评估标签选择窗口、超参数或权重。

## 实现

视觉主干、分类头和状态写回冻结。位置继承原权重，Actor 最后 512 维特征并联零初始化线性层和 Sigmoid。尺度归一化动作 s 映射为 64 + 96s，初始边长 112。位置动作顺序为 y、x，左上角等于位置动作乘以 288 减去当前边长所得的可移动范围。框保持在图内，改变边长可能使中心移动。所有物理窗口重采样为 112×112，再生成 7×7 局部特征。像素、上下文和写回坐标使用同一仿射变换。记录的边长为策略输出，执行时随坐标精度舍入。

训练动作在高斯采样后逐维截到 [0,1]。区间内部按密度计分，边界按对应尾部概率计分。各维相加得到联合对数概率，使用一次联合 PPO 比率裁剪。原高斯熵在固定标准差下为常数。位置与尺度使用独立随机流，评估取策略均值。奖励为前一步减当前步的真实类别交叉熵。GAE γ 为 0.5，λ 为 0.84，PPO 裁剪阈值 0.2。标准差按余弦从 0.25 减到 0.10。AdamW 对原策略参数用 1e-5，对新尺度层用 3e-4。逐参数核对冻结部分保持原值。

使用原续训脚本的权重和索引哈希，按每类 SHA-256 排序取 ImageNetV2 前八张训练，末两张留出。每种子每策略训练两轮，20 组，每组 800 条四步轨迹，更新五次。使用 73、107、191 三个种子的末轮模型。评估批量 128，ImageNet 50,000 张和 V2 留出 2,000 张均沿用项目历史评估集。报告三个种子准确率均值，不做分类集成。每张图先平均三个种子的配对差，再对 1,000 个类别配对重抽 10,000 次。95% 区间只反映给定这些种子时的类别抽样不确定性。多项辅助比较未做多重校正。

## 仓库里的文件

- [训练入口](scale_ppo.py) 依赖 [基础 PPO 训练循环](../ppo/continue_ppo.py) 和 [高斯边界计分](../ppo_boundary/logprob.py)。原版视觉模型和预训练权重沿用基础脚本设定。
- [full](full/) 保存各个种子的配置、训练记录、两个数据集的统计表和逐图分类对错。V2 还保留逐图预测与坐标。ImageNet 的完整预测和六个策略权重保留在 AES，仓库没有原始图片和权重。
- [复核脚本](check_top1.py) 只需 NumPy。运行下方第一条命令可复算两组 Top-1 及配对区间，不需要 GPU。第二条命令从逐图记录重建 V2 统计，会写入 `full/v2-summary.json`。

## 在本仓库验证模型接口

从仓库根目录运行下列命令。安装 PyTorch、torchvision、Pillow、NumPy 及项目依赖后，可在 CPU 上核对裁剪坐标、初始四步输出、联合动作评分与梯度。这里使用随机输入，不能用来测量分类准确率。

```bash
python3 research/scale_ppo/test_scale.py
python3 research/ppo_boundary/test_logprob.py
```

## 复核

本地使用 Python 和 NumPy 在本目录运行以下命令，用归档的逐图正确性核对五组末步 Top-1 及主要差值区间。数组轴顺序为图像、种子、策略，策略顺序同上表。

```bash
python3 check_top1.py
python3 summarize_scale.py full --splits v2
```

AES 上的目录为 `~/SCI21/a6000/runs/q1/scale_ppo_1213`。完整预测、坐标、边长以及六个策略权重在 `full/<seed>/` 下。策略权重仅含训练过的参数，需覆盖到原始 AdaptiveNN checkpoint 上。相邻目录依赖 `ppo/continue_ppo.py` 和 `ppo_boundary/logprob.py`。原始图像、官方模型和数据索引路径见训练入口引用的原续训脚本。

训练时保留了原实验的校验条件。本仓库的 `adann/models/dynamic_deitS.py` 使用可扩展的状态更新函数，与实验所用官方文件的字节校验值不同。模型接口测试可直接使用本仓库的 `adann/`。从头复跑本次续训需另外准备基础脚本 [metadata](../ppo/continue_ppo.py#L42-L56) 列出的官方模型源码、训练引擎、权重和数据索引，并提供索引对应的图像。仅核对归档 Top-1 时无需这些资源。

全新训练时，在仓库的 `research` 目录下创建一个空目录，只复制脚本。仓库中的 `full` 是评估归档，含训练记录但不含权重，无法用来断点续训。下列命令从 `research/scale_ppo` 目录运行，假设已按基础脚本准备好 `~/SCI21`、预训练权重、图片、索引及 Python 环境。可按需调整卡号。

```bash
set -e
run_dir=$(mktemp -d ../scale_run.XXXXXXXX)
cp ./*.py ./run.sh "$run_dir/"
cd "$run_dir"
py="$HOME/adaptiveNN-scale/.env/bin/python"
bash run.sh 0 smoke
for seed in 73 107 191; do
  bash run.sh 0 "$seed"
  CUDA_VISIBLE_DEVICES=0 "$py" mean_control.py "$seed"
done
"$py" summarize_scale.py full
"$py" compare_mean.py
"$py" check_top1.py --pack
```
