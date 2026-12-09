# RGB引导观察窗口实验

这是基于官方权重的推理启发式。模型先按原策略确定位置，再从80、112、160像素的物理窗口中选择边长。局部编码器始终接收112乘112输入。

原版models/dynamic_deitS.py保持不变。新增models/rgb_scale.py中的RGBScaleDeiTS子类只替换裁剪方法，复用原来的状态、局部编码和特征融合。

## 如何选择大小

对反归一化后的RGB做3乘3均值平滑，在原始288输入上计算颜色统计。候选窗口中心60%边长的正方形作为内部，其余部分作为外围环。

C是内部与外围RGB均值差的通道均方根。
G是窗口中相邻RGB差的均值。
V是内部各颜色通道标准差的均值。

评分为C + 0.5G - 0.25V - 0.05abs(log(side/112))。按112、80、160的顺序处理，精确同分优先112。评分参数在读取准确率结果前冻结。

选择器只接收图像及由actor决定的中心，不接收标签、目标框或大小目标组别。边界外的大窗口被禁用，中心不移动。窗口变化后，像素采样、上下文采样和写回坐标共同使用同一个theta。

原版AMP下的位置计算可能有半精度取整。实现保留原版theta计算及112对角项，避免把数值变化误当成尺度效果。

## 运行

在仓库根目录运行：

~~~powershell
& 'D:\adaptiveNN\.venv\Scripts\python.exe' .\adann\tests\test_rgb_scale.py
& 'D:\adaptiveNN\.venv\Scripts\python.exe' .\adann\evaluate_rgb_scale.py --smoke
& 'D:\adaptiveNN\.venv\Scripts\python.exe' .\adann\evaluate_rgb_scale.py --output .\experiments\rgb_scale_pilot\another-run
~~~

默认数据根目录是仓库父目录下的data/imagenet，权重是仓库父目录下的AdaptiveNN_ckpt.pth。其他电脑通过--data-root和--checkpoint指定位置。已完成的输出目录不会被覆盖，重复实验时指定新的--output。

## 600张小规模对比

预处理与旧基线一致，先将短边缩放到311，再中心裁剪为288乘288，使用ImageNet均值和标准差归一化。

分组依据是预处理后最大的可见同类目标框占输入面积的比例。大于0且不超过10%为小目标，不低于40%为大目标，完全裁掉的目标不参与抽样。

从同时具备大小目标的758个类别中，以seed42选择300类。每类在两个组各随机选一张，共600张。selection.json在推理前保存，每个方法使用同一份清单。目标大小只用于分组统计。

比较fixed、rgb、random三种方法，全部使用同一权重、两次局部观察和相同的batch size。random只在当前位置合法的边长中等概率选择。第一眼位置相同，后续位置可能因状态变化而分化。

metrics.json包含各组各步Top-1和Top-5、与fixed相比的纠错和退化数量、按类别配对重采样的差值区间、选择的边长分布与重复预测检查。

本次是一个固定样本、一个权重的探索性实验。只有在更独立的样本和不同设置下重复，才能判断是否具有稳定收益。

## 计时口径

先预热，再对三种方法交错执行五次。计时包括模型前向、尺度选择、裁剪日志生成和原版辅助整图分支，不包括图像读取、预处理、CPU到GPU传输和日志复制回CPU。

这是batch前向时间除以样本数，不是单张交互延迟。fixed调用原版裁剪，同时保留实验日志；已验证输出与原版逐位一致，但该计时不等同于完全不带日志的原版入口。

profiler.txt来自单独的一次RGB剖析，不混入报告的计时。数据读取与第一轮全部方法的总耗时另行记录。

## 代码与结果

models/rgb_scale.py负责RGB评分、合法候选窗口和一致的裁剪映射。
evaluate_rgb_scale.py负责冻结样本、严格加载、原版等价检查和配对评测。
tests/test_rgb_scale.py检查三种动作精度下的112等价性、固定中心、边界限制和合成颜色区域。
experiments/rgb_scale_pilot/run-seed42-n300保存正式小规模对比。


## 固定80、112、160的后续消融

evaluate_fixed_scales.py直接复制上一轮selection.json，逐字节核对其哈希，并验证权重与旧模型文件没有变化。固定112重跑的全部600张Top-5及两次Actor动作均与上一轮相同。

FixedWindowDeiTS在models/fixed_scale.py中实现，不修改RGB规则。80、112、160表示原图上的覆盖边长，局部网络输入始终112。

固定160保持原Actor中心，窗口越界时沿用grid_sample的归一化零填充。另有legal160对照，越界时退回112。没有通过移动中心来隐藏越界。

同一第一眼中心能完整放入160的208张图像作为额外共同子集，仅比较第一眼。两次观察的完整结果允许后续Actor根据新状态改变位置。

第一眼还检查RGB所选尺寸与对应固定尺寸的Top-5完全一致。这样可以用标签事后统计RGB错过了多少正确的合法尺寸。这个诊断上限不属于可部署算法，不能当作模型成绩。

运行消融、分析和独立核验：

~~~powershell
& 'D:\adaptiveNN\.venv\Scripts\python.exe' .\adann\evaluate_fixed_scales.py --output .\experiments\fixed_scale_ablation\another-run
& 'D:\adaptiveNN\.venv\Scripts\python.exe' .\adann\analyze_fixed_scales.py .\experiments\fixed_scale_ablation\another-run
& 'D:\adaptiveNN\.venv\Scripts\python.exe' .\adann\verify_fixed_scales.py .\experiments\fixed_scale_ablation\another-run
~~~

原始推理指标保存在metrics-inference.json，分析后的指标为metrics.json。共同子集总体的类别簇可能有一张或两张图像，分析脚本按重采样图像总数加权计算总体区间。每个大小目标组每类至多一张，其配对统计不受影响。

本轮完整记录位于experiments/fixed_scale_ablation/run-same600，包含report.txt、comparison.png、逐图预测、冻结协议和独立核验结果。当前结果只对应这一份600张样本和官方固定尺度权重，未重新训练。
