import json,io,numpy as np,pyarrow.parquet as pq
from pathlib import Path
from PIL import Image,ImageDraw
from torchvision import transforms
from torchvision.models import ResNet50_Weights
from evaluate_baseline import ValidationDataset
root=Path(__file__).resolve().parent
class_names=ResNet50_Weights.DEFAULT.meta['categories']
rows=pq.read_table(root/'validation.parquet',columns=['image','label','id']).to_pylist()
data=ValidationDataset(rows)
chosen=list(range(len(rows)))
for output in [root/'results-cpu',root/'results-cuda']:
    if not (output/'predictions.json').exists():
        continue
    predictions=json.loads((output/'predictions.json').read_text(encoding='utf-8'))
    stage_names=list(predictions[0]['top5'])
    groups=[('corrected',lambda x:x['top5']['glance'][0]!=x['label'] and x['top5']['focus_2'][0]==x['label']),('regressed',lambda x:x['top5']['glance'][0]==x['label'] and x['top5']['focus_2'][0]!=x['label']),('still_wrong',lambda x:x['top5']['glance'][0]!=x['label'] and x['top5']['focus_2'][0]!=x['label']),('still_correct',lambda x:x['top5']['glance'][0]==x['label'] and x['top5']['focus_2'][0]==x['label'])]
    selected=[]
    generator=np.random.default_rng(42)
    for group,predicate in groups:
        candidates=[x for x in predictions if predicate(x)]
        selected.extend((group,candidates[int(i)]) for i in sorted(generator.choice(len(candidates),min(3,len(candidates)),replace=False)))
    sheet=Image.new('RGB',(900,356*((len(selected)+2)//3)),(248,248,248))
    row_by_source={source:i for i,source in enumerate(chosen)}
    for i,(group,record) in enumerate(selected):
        image=data.original(row_by_source[record['index']])
        image=transforms.CenterCrop(288)(transforms.Resize(int(288/0.925),interpolation=transforms.InterpolationMode.BICUBIC)(image))
        draw=ImageDraw.Draw(image)
        for step,action in enumerate(record['actions'][:2]):
            y,x=action[0]*176,action[1]*176
            draw.rectangle((x,y,x+112,y+112),outline=('red' if step==0 else 'blue'),width=3)
            draw.text((x+3,y+3),str(step+1),fill=('red' if step==0 else 'blue'),stroke_width=1,stroke_fill='white')
        x,y=(i%3)*300+6,(i//3)*356+4
        sheet.paste(image,(x,y))
        draw=ImageDraw.Draw(sheet)
        draw.text((x,y+292),f'{group} | true: {class_names[record["label"]]}',fill='black')
        for offset,stage in enumerate(stage_names[:3]):
            draw.text((x,y+306+offset*13),f'{stage}: {class_names[record["top5"][stage][0]]}',fill='black')
    sheet.save(output/'examples.png')
