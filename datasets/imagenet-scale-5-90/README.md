# ImageNet 大、小目标子集

为 AdaNN 的观察窗口实验构建。照片来自 ImageNet-1K 验证集，按目标框在 AdaNN 输入画面中的面积占比分组。

**[下载完整数据集 ZIP](https://github.com/wang4578/adann-scale-project/releases/download/imagenet-scale-5-90-v1/imagenet-scale-5-90.zip)** · [SHA-256 校验文件](https://github.com/wang4578/adann-scale-project/releases/download/imagenet-scale-5-90-v1/imagenet-scale-5-90.zip.sha256) · [查看发布页](https://github.com/wang4578/adann-scale-project/releases/tag/imagenet-scale-5-90-v1)

使用有仓库访问权限的 GitHub 账号登录后即可下载。ZIP 解压后包含原图、筛选脚本、标注和清单，可以直接使用。

| 分组 | 标注框面积占比 | 原图数 | 原图大小 |
|---|---:|---:|---:|
| 小目标 | ≤5% | 1,106 | 153.24 MB |
| 大目标 | ≥90% | 2,559 | 336.31 MB |
| **合计** | | **3,665** | **489.55 MB** |

共覆盖 896 个 ImageNet 类别，其中 219 类在两组中都有样本。

## 筛选方法

1. 从官方 50,000 份验证集标注中读取类别和目标框。每张图只取有一个标注框的样本。
2. 按 AdaNN 验证设置，将原图短边等比缩放至 311 像素，再做 288 × 288 的中心裁剪。标注框随图映射到裁剪后画面内，框的坐标由 `(xmin−1, ymin−1, xmax, ymax)` 开始换算。
3. 只保留裁剪后仍有至少 80% 框面积可见的图片。这个保留率以映射到输入坐标系、与画面边界求交前的标注框面积为分母。
4. 用画面内的标注框面积除以 288²。结果 ≤5% 归入 `small`，≥90% 归入 `large`。分组使用未四舍五入的比例。

例如，同为热气球的两张图在裁剪后分别占 2.28% 和 95.01%。图中彩框为定位标注，矩形内也可能包含背景。

![两组样本在 AdaNN 输入画面中的标注框与占比](preview.png)

## 文件结构

```text
imagenet-scale-5-90/
├── screen_imagenet.py    # 带中文注释的筛选脚本
├── requirements.txt     # 图像解码依赖
├── annotations/         # 官方验证集框标注
├── manifest.csv         # 类别、框坐标、占比、路径及每张原图的 SHA-256
├── preview.png          # 四对同类大小样本
└── images/              # 从 Release 下载 ZIP 并解压取得
    ├── small/<WNID>/
    └── large/<WNID>/
```

`manifest.csv` 的 `box_ratio` 为 0 到 1 的面积比，`image_path` 为相对此目录的路径。用 AdaNN 评测时，原图照常走模型预处理，类别按 `wnid` 对齐 ImageNet-1K 的 1,000 类索引。

## 复现

在此目录运行以下命令。示例已用 Python 3.12 验证。

```powershell
python -m pip install -r requirements.txt
python .\screen_imagenet.py
```

脚本从标注重新筛选图片并生成 `manifest.csv`。已有图片会直接读取和校验尺寸，缺少的图片会从固定版本的公开镜像下载。也可以指定本地的 ImageNet 验证集 tar 或已解压的原图目录。

```powershell
python .\screen_imagenet.py --images-from D:\ImageNet\ILSVRC2012_img_val.tar --output D:\ImageNet\scale-5-90
```

## 数据和代码来源

数据来自 ImageNet 的验证集和定位标注。标注包 MD5 为 `f4cd18b5ea29fe6bbea62ec9c20d80f0`。使用该子集，请引用原 ImageNet 和 ILSVRC 论文。[ImageNet 官方下载与引用](https://image-net.org/challenges/LSVRC/2012/2012-downloads.php) · [原图固定镜像版本](https://huggingface.co/datasets/danaroth/imagenet_val/tree/902e934f29add99c41df91c56ba8d32ab06a474e) · [AdaNN 验证预处理代码](https://github.com/LeapLabTHU/AdaptiveNN/blob/020bf8d33271d7b02e2e63829e4b13d987868b89/dataset_utils.py#L77-L87)
