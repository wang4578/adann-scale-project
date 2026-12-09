import json
from pathlib import Path

root = Path(__file__).resolve().parent
data = root / "data" / "imagenet"
summary = json.loads((data / "ready-summary.json").read_text(encoding="utf-8"))
check = json.loads((data / "shared-repository-data-check.json").read_text(encoding="utf-8"))
mapping = summary["previous_parquet_mapping"]
text = f"""课程项目本地源码与数据使用说明

共享源码
仓库：https://github.com/wang4578/adann-scale-project
本地目录：{root / 'adann-scale-project'}
当前提交：{check['commit']}
本次未修改共享仓库源码，也未向 GitHub 推送文件。

当前数据
验证图像：{summary['images']}张，{summary['classes']}类，每类{summary['images_per_class']}张。
目标框：{summary['annotation_files']}份图像标注，共{summary['objects']}个目标框。
图像和标注均已通过官方发布的MD5校验。
已有14个Parquet分片和预训练权重已重新核对SHA-256。

常用路径
原代码数据根目录 data_path：{data}
验证图像目录：{data / 'val'}
逐图索引：{data / 'validation-index.jsonl'}
原始目标框索引：{data / 'annotation-index.jsonl'}
旧Parquet与官方文件名的对应：{data / 'previous-parquet-mapping.jsonl'}
每类一张的1000张试运行清单：{data / 'smoke-1000.txt'}
本地路径配置：{data / 'local-paths.json'}
预训练权重：{root / 'AdaptiveNN_ckpt.pth'}
运行环境：{root / '.venv' / 'Scripts' / 'python.exe'}

数据内容
val目录使用ImageFolder结构，类别目录名为官方WNID，图片保留官方ILSVRC2012_val文件名。
validation-index.jsonl保留每张图的类别、原始图像尺寸、全部目标框和图片SHA-256。
largest_box_area_ratio_original记录最大的同类目标框占原图的面积比例。
largest_box_area_ratio_288记录Resize(311)、CenterCrop(288)后可见的最大目标框面积比例。
目标框原始坐标保留在raw_xml_xyxy，面积摘要按坐标差计算。
处理后的框按标注尺寸与实际图片尺寸缩放，再映射到288输入并裁剪边界。
标注尺寸与图像尺寸不一致的图像数：{summary['annotation_image_size_mismatches']}。
中心裁剪后所有目标框均不可见的图像数：{summary['fully_cropped_out_target_images']}。
预处理后可见面积为0的样本单独统计，不直接视为小目标。
目前保留连续面积比例，尚未设定大小目标的分组阈值。
目标框和面积用于分组评估，RGB尺度策略仍以图像和模型状态为输入。

旧结果复用
字节匹配统计：{json.dumps(mapping, ensure_ascii=False)}
只有unique_exact_byte_match可唯一连接到官方文件名。
ambiguous_exact_byte_match保留所有候选文件名，不能任意挑选一个目标框。
no_exact_byte_match不建立推测性对应关系。
旧评测的shard、row与本索引字段一致，原有数据及结果均保留。
1张未精确匹配的图像已另存差异记录，后续正式实验统一使用通过官方MD5的归档图像。

数据加载验证
已调用共享仓库adann/dataset_utils.py的build_dataset(False, args)读取验证集。
已检查全部50000张图片的ImageFolder标签与标注索引一致。
已对真实图片执行原版预处理，得到3×288×288且数值有限的张量。
核验记录：{data / 'shared-repository-data-check.json'}
完整数据摘要：{data / 'ready-summary.json'}

使用边界
当前准备的是预训练模型验证、窗口尺度对比和目标大小分析所需的数据，尚未下载训练集。
原版main_ppo.py即使使用--eval，也会先创建训练集加载器。
因此，现阶段不要直接照搬GET_STARTED.md中的评测命令。
此前的独立评测脚本可继续使用已有Parquet验证集。
新数据已通过原版验证集加载器检查，后续尺度实验可从data_path加载val。
不需要为了修复评测入口而下载完整训练集。

恢复与重建
如下载中断，在D:\\adaptiveNN下运行：
.\\.venv\\Scripts\\python.exe .\\download_coursework_data.py

图像归档下载完成后，运行：
.\\.venv\\Scripts\\python.exe .\\prepare_coursework_data.py

核验共享仓库的数据读取：
.\\.venv\\Scripts\\python.exe .\\verify_coursework_data.py

来源与可复现记录
官方下载与MD5：https://image-net.org/challenges/LSVRC/2012/2012-downloads.php
镜像固定版本：https://huggingface.co/datasets/satabios/imagenet_val/tree/1f582259dd8c165c13c062ac648cd00c98e33b49
文件大小、SHA-256和标签清单来源：{data / 'download-manifest.json'}
"""
(root / "coursework-data-guide.txt").write_text(text, encoding="utf-8-sig")
print("DATA_GUIDE_WRITTEN")
