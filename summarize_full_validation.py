import hashlib,io,json,os,textwrap,time
from collections import Counter
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from PIL import Image,ImageDraw
from torchvision import transforms
from torchvision.models import ResNet50_Weights
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parent
output=root/'results-full-imagenet'
cache=Path(os.environ.get('ADAPTIVE_FULL_DATA',str(root/'full-validation-data')))
summary=json.loads((output/'metrics.json').read_text(encoding='utf-8'))
predictions=json.loads((output/'predictions.json').read_text(encoding='utf-8'))
manifest=json.loads((root/'full-validation-manifest.json').read_text(encoding='utf-8'))
names=ResNet50_Weights.DEFAULT.meta['categories']
stages=['glance','focus_1','focus_2','focus_3','focus_4']
assert summary['complete'] and len(predictions)==summary['samples']==50000
assert len({(p['shard'],p['row']) for p in predictions})==50000
label_counts=Counter(p['label'] for p in predictions)
assert len(label_counts)==1000 and set(label_counts.values())=={50}
for stage in stages:
    one=sum(p['top5'][stage][0]==p['label'] for p in predictions)
    five=sum(p['label'] in p['top5'][stage] for p in predictions)
    assert one==summary['metrics'][stage]['correct_top1']
    assert five==summary['metrics'][stage]['correct_top5']
for index,record in enumerate(manifest['files']):
    source=cache/Path(record['path']).name
    assert source.stat().st_size==record['size']
    labels=pq.read_table(source,columns=['label'])['label'].to_pylist()
    part=[p for p in predictions if p['shard']==index]
    assert len(part)==len(labels)==record['rows']
    assert [p['label'] for p in part]==labels
mapping=json.loads((output/'label-mapping.json').read_text(encoding='utf-8'))
assert mapping['verified'] and summary['weights_strict']
verification={'samples':50000,'classes':1000,'samples_per_class':50,'unique_shard_row_pairs':50000,'metrics_recomputed_from_saved_predictions':True,'all_prediction_labels_match_parquet':True,'canonical_label_mapping_verified':True,'strict_official_checkpoint_loaded':True,'file_sizes_match_pinned_manifest':True}
(output/'verification.json').write_text(json.dumps(verification,indent=2),encoding='utf-8')
metrics=summary['metrics']
fig,ax=plt.subplots(figsize=(7.5,4.5))
for metric,label,color in [('top1','Top-1','#225f9c'),('top5','Top-5','#555555')]:
    values=[metrics[s][metric] for s in stages]
    ax.plot(range(5),values,marker='o',label=label,color=color,linewidth=1.8)
    for x,value in enumerate(values):
        ax.annotate(f'{value:.2f}',(x,value),xytext=(0,7),textcoords='offset points',ha='center',fontsize=9)
ax.set_xticks(range(5))
ax.set_xlabel('Number of local observations after the initial glance')
ax.set_ylabel('Accuracy (%)')
ax.set_title('AdaptiveNN-DeiT-S on all 50,000 ImageNet validation images')
ax.set_ylim(min(metrics[s]['top1'] for s in stages)-4,100)
ax.spines[['top','right']].set_visible(False)
ax.grid(axis='y',alpha=0.2)
ax.legend(frameon=False,loc='lower right')
fig.text(0.12,0.015,'Source: mrm8488/ImageNet1K-val, pinned revision; official checkpoint; 288 px input.',fontsize=8,color='#555555')
fig.tight_layout(rect=[0,0.04,1,1])
fig.savefig(output/'accuracy-by-observation.png',dpi=200)
plt.close(fig)
groups=[('corrected',lambda p:p['top5']['glance'][0]!=p['label'] and p['top5']['focus_2'][0]==p['label']),('regressed',lambda p:p['top5']['glance'][0]==p['label'] and p['top5']['focus_2'][0]!=p['label']),('still_wrong',lambda p:p['top5']['glance'][0]!=p['label'] and p['top5']['focus_2'][0]!=p['label']),('still_correct',lambda p:p['top5']['glance'][0]==p['label'] and p['top5']['focus_2'][0]==p['label'])]
generator=np.random.default_rng(42)
selected=[]
for group,predicate in groups:
    candidates=[p for p in predictions if predicate(p)]
    selected.extend((group,candidates[int(i)]) for i in sorted(generator.choice(len(candidates),2,replace=False)))
rows_by_shard={}
for shard in sorted({p['shard'] for _,p in selected}):
    table=pq.read_table(cache/Path(manifest['files'][shard]['path']).name)
    indices={p['row'] for _,p in selected if p['shard']==shard}
    rows_by_shard[shard]={index:table.slice(index,1).to_pylist()[0] for index in indices}
    del table
sheet=Image.new('RGB',(600,372*4),(248,248,248))
for index,(group,record) in enumerate(selected):
    raw=rows_by_shard[record['shard']][record['row']]['image']['bytes']
    image=Image.open(io.BytesIO(raw)).convert('RGB')
    image=transforms.CenterCrop(288)(transforms.Resize(int(288/0.925),interpolation=transforms.InterpolationMode.BICUBIC)(image))
    draw=ImageDraw.Draw(image)
    for step,action in enumerate(record['actions'][:2]):
        y,x=action[0]*176,action[1]*176
        color='red' if step==0 else 'blue'
        draw.rectangle((x,y,x+112,y+112),outline=color,width=3)
        draw.text((x+3,y+3),str(step+1),fill=color,stroke_width=1,stroke_fill='white')
    x,y=(index%2)*300+6,(index//2)*372+4
    sheet.paste(image,(x,y))
    draw=ImageDraw.Draw(sheet)
    draw.text((x,y+292),group+' | true: '+names[record['label']],fill='black')
    for offset,stage in enumerate(stages[:3]):
        draw.text((x,y+307+offset*14),stage+': '+names[record['top5'][stage][0]],fill='black')
sheet.save(output/'examples-full-validation.png')
del rows_by_shard
seconds=sum(p['eval_seconds'] for p in summary['shard_times'])
lines=['AdaptiveNN 完整 ImageNet 验证集实测','',f'已完成 {summary["samples"]} 张、{summary["classes"]} 类，每类 50 张。全部图片均参与评测，没有抽样。','数据来自公开的完整验证集镜像；分片文件名中的 train 是镜像的存储命名，本次只执行验证，不训练模型。',f'数据源：https://huggingface.co/datasets/{summary["dataset_repository"]}',f'固定版本：{summary["dataset_revision"]}','全部 14 个分片合计 6,692,463,167 字节。下载时逐文件校验 SHA256。','',f'模型：官方 AdaptiveNN-DeiT-S，严格加载全部预训练权重。',f'官方源码：https://github.com/LeapLabTHU/AdaptiveNN',f'源码版本：{summary["official_commit"]}',f'权重 SHA256：{summary["checkpoint_sha256"]}','配置：288×288 输入，粗看和局部输入 112×112，crop_pct=0.925，一次粗看后最多四次局部观察。','保留官方模型前向与预处理，没有改变选点策略、观察窗口或分类头。','为适配本机采用单卡、批量 64；官方示例批量为 512。使用官方评估相同的 CUDA 混合精度。','', '全量准确率']
for stage in stages:
    value=metrics[stage]
    lines.append(f'{stage}: Top-1 {value["top1"]:.3f}%，Top-5 {value["top5"]:.3f}%；Top-1 正确 {value["correct_top1"]}/50000。')
lines+=['',f'两次局部观察相对粗看提升 {metrics["focus_2"]["top1"]-metrics["glance"]["top1"]:.3f} 个百分点。',f'两次观察纠正 {summary["two_focus_changes"]["corrected"]} 张，新增错误 {summary["two_focus_changes"]["regressed"]} 张。',f'四次局部观察相对粗看提升 {metrics["focus_4"]["top1"]-metrics["glance"]["top1"]:.3f} 个百分点。','',f'设备：{summary["device"]}；PyTorch {summary["torch"]}；批量 64。',f'模型前向平均 {summary["model_forward_ms_per_image"]:.3f} ms/张，按批量摊销，不含图像解码与预处理。',f'14 片实际评测耗时合计 {seconds:.1f} 秒，含图像解码与预处理，不含下载和读取 Parquet 文件。',f'本进程峰值显存分配 {summary["peak_allocated_vram_mb"]:.1f} MiB，不含其他应用。','耗时保留了官方 forward 中的整图 focus 辅助分支，不能当作去除该分支后的部署耗时。','','验证检查：50000 个分片行索引无重复；1000 类各 50 张；标签与原 Parquet 逐行对应；1000 类索引与标准 synset 映射一致；所有准确率均从保存的逐图预测独立重算。','案例为固定随机种子抽取，包含纠错、退化、持续错误、持续正确各两例；红框为第一眼，蓝框为第二眼。','这次完成的是官方预训练模型的完整 ImageNet 验证评测，不涉及重新训练或论文其他数据集。','',f'原始完整数据位置：{cache}']
(output/'全量验证结果.txt').write_text('\n'.join(lines),encoding='utf-8-sig')
print('VERIFIED_FULL_VALIDATION',json.dumps(verification),flush=True)
print('FINAL_METRICS',json.dumps(metrics),flush=True)
