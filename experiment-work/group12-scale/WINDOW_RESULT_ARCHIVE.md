# 逐眼窗口结果存档

这些全量结果文件记录了筛选分数、50,000 张汇总及 42,209 张留出区间。服务器端曾用逐图表重算这些指标。当前本地保留的汇总与复核文件中，逐图 SHA-256 一致。

| 汇总文件 | 服务器原始逐图压缩表 SHA-256 |
| --- | --- |
| [window-results.json](adaptive-windows-aes-dec09/window-results.json) | `fa9062ffb4500f0e97bf8d4925844bed2727087a413c406182fab65f79899af8` |
| [window-continuous-results.json](adaptive-windows-aes-dec09/window-continuous-results.json) | `bcf7604fec6cf9b99b423f30f7b14adb09a4503e0104e2c062c31021f429cc50` |
| [window-mlp-results.json](adaptive-windows-aes-dec09/window-mlp-results.json) | `4f384cb321f10b7d47cef236327fa183ac9d5d72da9b55a0bafc7755822695d0` |
| [window-mlp-active-results.json](adaptive-windows-aes-dec09/window-mlp-active-results.json) | `b7a92c5344b842c72f21f80ca074e342a11ee31da51c63481a4fab34b7f71fc7` |

四份全量逐图压缩表仍在 AES 的实验目录。本次连接跳板机在 SSH 握手阶段超时，仓库随附分类汇总、归档摘要及选型配置。

队友 762 张测试集的 [逐图预测表](adaptive-windows-aes-dec09/team-test-predictions.csv.gz) 已随仓库提交，并与 [汇总](adaptive-windows-aes-dec09/team-results.json) 和 [复核](adaptive-windows-aes-dec09/verified-team.json) 核对。
