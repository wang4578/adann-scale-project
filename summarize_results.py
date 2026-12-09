import csv,json,platform,sys
from pathlib import Path
from torchvision.models import ResNet50_Weights
root=Path(__file__).resolve().parent
names=ResNet50_Weights.DEFAULT.meta['categories']
provenance=json.loads((root/'provenance.json').read_text(encoding='utf-8'))
folders=[p for p in [root/'results-cpu',root/'results-cuda'] if (p/'metrics.json').exists()]
for folder in folders:
    summary=json.loads((folder/'metrics.json').read_text(encoding='utf-8'))
    summary['dataset_revision']=provenance['dataset_revision']
    summary['platform']=platform.platform()
    summary['python']=sys.version
    (folder/'metrics.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    predictions=json.loads((folder/'predictions.json').read_text(encoding='utf-8'))
    stages=list(summary['metrics'])
    with (folder/'predictions.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.writer(f)
        writer.writerow(['dataset_row','id','label_index','label_name']+[stage+'_prediction' for stage in stages]+[stage+'_correct' for stage in stages])
        for record in predictions:
            writer.writerow([record['index'],record['id'],record['label'],names[record['label']]]+[names[record['top5'][s][0]] for s in stages]+[int(record['top5'][s][0]==record['label']) for s in stages])
if not folders:
    raise RuntimeError('No completed evaluation')
folder=folders[-1]
summary=json.loads((folder/'metrics.json').read_text(encoding='utf-8'))
metrics=summary['metrics']
lines=['AdaptiveNN 官方预训练模型 baseline 实测','',f'数据：{summary["samples"]} 张 ImageNet 验证图，{summary["classes"]} 类，每类 3 张。','来源：公开的第三方 ImageNet 验证子集，并非完整 50000 张官方验证集。','任务：保持 1000 类输出，未训练或微调模型，未改变观察窗口或选点策略。','输入：288×288；粗看与局部编码器输入均为 112×112；中心裁剪比例 0.925。','权重构造保留 4 次局部观察的全部参数，按前两次输出评估课程方案 baseline。','官方评估默认 4 次局部观察，本次同时保留第 3、4 次结果作为参照。','']
for stage,result in metrics.items():
    lo,hi=result['top1_wilson95']
    lines.append(f'{stage}: Top-1 {result["top1"]:.2f}%，Top-5 {result["top5"]:.2f}%，Top-1 的 Wilson 95% 区间 [{lo:.2f}%, {hi:.2f}%]。')
lines+=['',f'两次局部观察相对粗看提升 {metrics["focus_2"]["top1"]-metrics["glance"]["top1"]:.2f} 个百分点。',f'纠正 {summary["two_focus_changes"]["corrected"]} 张，新增错误 {summary["two_focus_changes"]["regressed"]} 张。','']
for p in folders:
    s=json.loads((p/'metrics.json').read_text(encoding='utf-8'))
    lines.append(f'设备：{s["device"]}，{s["gpu"] or "CPU"}；PyTorch {s["torch"]}；评估批量 {s["batch_size"]}。')
    lines.append(f'完整 {s["max_focus_steps"]} 次局部观察前向平均耗时：{s["model_forward_ms_per_image"]:.2f} ms/张，按批量摊销，不含图像解码与预处理。')
    for step,b in s['benchmark'].items():
        lines.append(f'{step} 次局部观察的重复计时：批量 {b["batch_size"]}，批次耗时中位数 {b["median_batch_ms"]:.2f} ms，摊销 {b["median_ms_per_image"]:.2f} ms/张。')
    if s['peak_allocated_vram_mb'] is not None:
        lines.append(f'本进程峰值显存分配：{s["peak_allocated_vram_mb"]:.1f} MiB，包含 4 次局部观察评估；不含其他应用占用。')
lines+=['','耗时限制：原版 forward 会额外计算整图 focus 辅助分支。本次完整保留该行为，耗时包含这个额外分支，不能当成精简推理部署的延迟。','子集限制：结果是公开 3000 张子集的初步验证，不等同于完整 ImageNet 论文指标；第三方子集抽样方式未充分说明。','结论范围：这次验证的是原固定窗口模型能否运行，以及增加观察的实际收益，尚未验证多尺度方案是否更好。','案例图：红框为第 1 次局部观察，蓝框为第 2 次；包含纠错、退化、持续错误和持续正确案例。','','复现信息',json.dumps(provenance,ensure_ascii=False,indent=2),f'checkpoint sha256: {summary["checkpoint_sha256"]}','',f'原始运行目录：{root}']
(root/'实验结果.txt').write_text('\n'.join(lines),encoding='utf-8-sig')
print('\n'.join(lines[:19]))
