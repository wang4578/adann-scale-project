# 从原始图像复现测评

从仓库根目录运行。五个外部数据集的正式评测使用 NVIDIA RTX 6000 Ada、PyTorch 2.7.1+cu128、batch size 32 和 4 个 CPU 线程。推理入口保存原版粗看和四次观察、单视角、联合方案的逐图排名、置信度、真实类概率及运行元数据。 [其他实验的运行口径](../ARCHIVE.md)

## 准备冻结模型

使用 Linux 和 Python 3.11 或 3.12 的虚拟环境。项目源码、冻结读出配置和小型门控权重已随包提供，目录为 `vendor/project`。

```bash
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r evaluation/requirements-score.txt
python -m pip install pillow timm==1.0.24 safetensors==0.6.2
PROJECT=vendor/project

mkdir -p weights/mobile
cp "$PROJECT"/experiment-work/group12-scale/mobile-global-model/{config,source}.json weights/mobile/
curl --fail --location --output weights/mobile/model.safetensors \
  https://huggingface.co/timm/mobilenetv4_hybrid_medium.ix_e550_r256_in1k/resolve/e52eade7d435eb5dec7c61a1e466a1528f69f496/model.safetensors
python "$PROJECT/adann/prepare_mobile_global.py" --model-dir weights/mobile
```

将官方 AdaptiveNN 权重保存为 `weights/AdaptiveNN_ckpt.pth`。测评入口校验该文件的 SHA-256（`b7413f83fb5b99aeba76ff60c66c3049c6c4f4232c6f530e5e414ee214b2a316`）和冻结配置。导出脚本校验 MobileNetV4 原始权重。不同环境重新导出的 TorchScript 文件可有不同哈希，原 GPU 导出文件的 SHA-256 为 `b20a060ac52b87e3f60ae0c3c1a64f98299763d61f22e4acf16ba66c71a7f543`。[下载官方 AdaptiveNN 权重](https://drive.google.com/file/d/1OIPZyTozJatdd40VZKaJHsw0ShaujQ0Y/view)

## 准备数据

| 变量 | 指向的目录 | 数据来源 |
| --- | --- | --- |
| `R` | ImageNet-R 的 200 个 WNID 类别文件夹的父目录 | [ImageNet-R](https://github.com/hendrycks/imagenet-r) |
| `V2` | MatchedFrequency 中 `0` 到 `999` 的父目录 | [ImageNetV2 原始归档](https://huggingface.co/datasets/vaishaal/ImageNetV2/resolve/d626240/imagenetv2-matched-frequency.tar.gz) |
| `VAL` | ILSVRC2012 验证集 JPEG 所在目录，支持所有图放在同一层或按 WNID 分目录 | [ImageNet 验证集](https://www.image-net.org/challenges/LSVRC/2012/) |
| `C` | 已解压的 ImageNet-C，目录形如 `fog/5/n01440764/文件名.JPEG` | [ImageNet-C 归档](https://zenodo.org/records/2235448) |

把下面四个路径替换成实际解压位置。准备脚本读取固定的 1,000 个原图 ID，为干净组和 12 个失真条件建立符号链接，并逐文件校验失真 JPEG 的 SHA-256。原运行从固定版本镜像取得图片，字节以包内清单为准。 [干净组来源](../data/provenance/clean-source.json) · [失真组来源与对齐记录](../data/provenance/corrupt-source.json)

```bash
R=/datasets/imagenet-r
V2=/datasets/imagenetv2-matched-frequency-format-val
VAL=/datasets/ILSVRC2012/val
C=/datasets/imagenet-c
python evaluation/prepare_c.py --clean "$VAL" --corrupt "$C" --output inputs/heldout
```

两个外部类别子集沿用冻结的 ImageNet-1K 标签映射。准备脚本验证数据包 SHA-256，按照入选类别和官方测试集规则保存原始图片。设备、权重和样本清单的校验值保存在 `data/manifests/`。

```bash
python -m pip install pyarrow
mkdir -p inputs
curl --fail --location --output inputs/caltech-101.zip \
  https://huggingface.co/datasets/HuggingFaceM4/Caltech-101/resolve/main/caltech-101.zip
curl --fail --location --output inputs/oxford-test.parquet \
  https://huggingface.co/datasets/timm/oxford-iiit-pet/resolve/main/data/test-00000-of-00001.parquet
python evaluation/prepare_external.py caltech101-overlap inputs/caltech-101.zip inputs/caltech101-overlap
python evaluation/prepare_external.py oxford-pet-overlap inputs/oxford-test.parquet inputs/oxford-pet-overlap
```

## 运行模型并生成结果表

```bash
run_eval() {
  python evaluation/evaluate.py run --dataset "$1" --data "$2" --output "runs/$3" \
    --repo "$PROJECT" --checkpoint weights/AdaptiveNN_ckpt.pth --mobile-export weights/mobile \
    --device cuda --batch-size 32 --threads 4
}

run_eval imagenet-r  "$R"                     imagenet-r
run_eval imagenet-v2 "$V2"                    imagenet-v2
run_eval imagenet-1k inputs/heldout/clean     clean
run_eval imagenet-c  inputs/heldout/corrupt   corrupt
run_eval caltech101-overlap inputs/caltech101-overlap caltech101-overlap
run_eval oxford-pet-overlap inputs/oxford-pet-overlap oxford-pet-overlap
python evaluation/reproduce.py --predictions runs --output reproduced
python evaluation/reproduce_external.py --predictions runs --output reproduced
```

每次推理写入新的输出目录。`reproduce.py` 按冻结清单从全量 V2 预测中提取 2,000 张留出图，并对同一张图的两套预测配对计分。两个复算命令可加 `--check` 与归档表逐项对照。GPU、软件版本或低精度计算差异可能改变部分边界样本的排名或概率。随仓库保存的预测可精确复算发布表。追加的 CPU 诊断表始终使用原 CPU 归档。

模型输入沿用项目的匹配视野设置。AdaptiveNN 分支将短边缩放至 311 并中心裁剪至 288 × 288，MobileNetV4 分支将短边缩放至 346 并中心裁剪至 320 × 320。ImageNet-R 在官方 200 类内重新归一化后评分。V2、C、Caltech-101 和 Oxford-IIIT Pet 都在 1,000 个候选类内评分。

## ImageNet-1K 与窗口实验

独立原版复现入口从项目的固定版本 14 个 Parquet 分片读取图像。请在独立虚拟环境安装归档依赖。程序在 `vendor/project/results-full-imagenet` 写逐分片与汇总结果。

```bash
python -m pip install -r vendor/project/full-validation-requirements.txt
ln -s "$PWD/weights/AdaptiveNN_ckpt.pth" vendor/project/AdaptiveNN_ckpt.pth
python vendor/project/evaluate_full_validation.py
```

配对缩窗与 MLP 入口需要 `FULL` 目录中的 `validation-index.jsonl` 和按其 `relative_path` 放置的图片。将 `FULL` 换成实际地址。全量缩窗需要 50,000 张，MLP 阶段只需尺度发布子集的 3,665 张。精确复算归档的所有成绩使用 `reproduce_project.py --check`。

```bash
FULL=/datasets/adann-full
G=vendor/project/experiment-work/group12-scale
CKPT=weights/AdaptiveNN_ckpt.pth
cp "$G/full-aes-package/validation-index.jsonl" "$FULL/"
python vendor/project/adann/evaluate_full_second96.py \
  --data "$FULL" --checkpoint "$CKPT" --seen-list "$G/full-aes-package/full_seen.txt" \
  --out runs/second96 --devices 1
for phase in collect train pilot select test summarize; do
  python vendor/project/adann/evaluate_team_window_mlp.py \
    --phase "$phase" --parts 1 --data "$FULL" --checkpoint "$CKPT" \
    --manifest "$G/manifest.csv" --split "$G/ucr-aes-2gpu/split.csv" --out runs/team-window
done
```

固定窗推理读取按 `val/<WNID>/<JPEG>` 组织的原图。包内 600 张清单已保存目标框、标签和图像哈希。先用冻结清单生成两眼 RGB 试跑，再由固定窗入口沿用相同图片、模型权重与代码。原推理代码在此增加了 `--selection` 参数，以便在另一台机器读取这份清单。

```bash
SCALE_DATA=/datasets/adann-scale
python vendor/project/adann/evaluate_rgb_scale.py \
  --data-root "$SCALE_DATA" --checkpoint "$CKPT" --output runs/rgb600 --device cuda \
  --selection data/manifests/rgb600-selection.json
python vendor/project/adann/evaluate_fixed_scales.py \
  --previous-run runs/rgb600 --data-root "$SCALE_DATA" \
  --checkpoint "$CKPT" --output runs/fixed600 --device cuda
```

预先准备原架构实验的数据、同卡基线预测和各轮输入后，可以沿用项目入口跑全量分支、早期 V2 留出和各轮架构拟合。包内的逐图归档直接支撑这些已发布的主要对照表。 [项目原始运行说明](https://github.com/wang4578/adann-scale-project/blob/d0b5eb929e83142e34193805f6e419dd49abcfd7/docs/EXPERIMENT_REPRODUCTION.md) · [归档路径](../data/project/source-files.json)

[测评结果与指标说明](../RESULTS.md)
