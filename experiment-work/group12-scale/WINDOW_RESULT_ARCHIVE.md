# 逐眼窗口结果存档

四次全量评估均按原始参数计算 50,000 张 ImageNet 图像的结果及 42,209 张留出区间。下表的逐图压缩文件均已在 PR 分支上重新核对行数和 SHA-256。

| 试验汇总 | 50,000 张逐图预测 | 压缩文件 SHA-256 |
| --- | --- | --- |
| [window-results.json](adaptive-windows-aes-dec09/window-results.json) | [window-full-predictions.csv.gz](adaptive-windows-aes-dec09/window-full-predictions.csv.gz) | `fa9062ffb4500f0e97bf8d4925844bed2727087a413c406182fab65f79899af8` |
| [window-continuous-results.json](adaptive-windows-aes-dec09/window-continuous-results.json) | [window-continuous-full-predictions.csv.gz](adaptive-windows-aes-dec09/window-continuous-full-predictions.csv.gz) | `bcf7604fec6cf9b99b423f30f7b14adb09a4503e0104e2c062c31021f429cc50` |
| [window-mlp-results.json](adaptive-windows-aes-dec09/window-mlp-results.json) | [window-mlp-full-predictions.csv.gz](adaptive-windows-aes-dec09/window-mlp-full-predictions.csv.gz) | `4f384cb321f10b7d47cef236327fa183ac9d5d72da9b55a0bafc7755822695d0` |
| [window-mlp-active-results.json](adaptive-windows-aes-dec09/window-mlp-active-results.json) | [window-mlp-active-full-predictions.csv.gz](adaptive-windows-aes-dec09/window-mlp-active-full-predictions.csv.gz) | `b7a92c5344b842c72f21f80ca074e342a11ee31da51c63481a4fab34b7f71fc7` |

开发阶段保存 [原始窗口候选](adaptive-windows-aes-dec09/window-pilot-predictions.csv.gz)、[全量 MLP 候选](adaptive-windows-aes-dec09/window-mlp-pilot-predictions.csv.gz) 和 [队友子集 MLP 候选](adaptive-windows-aes-dec09/team-pilot-predictions.csv.gz)。

队友 762 张测试集的 [逐图预测](adaptive-windows-aes-dec09/team-test-predictions.csv.gz) 与 [汇总](adaptive-windows-aes-dec09/team-results.json) 和 [复核](adaptive-windows-aes-dec09/verified-team.json) 核对一致。
