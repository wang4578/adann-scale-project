import argparse,hashlib,io,json,os,sys,time,warnings
from collections import Counter
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image,ImageDraw,ImageFont
from torch.utils.data import Dataset,DataLoader
from torchvision import transforms
from torchvision.models import ResNet50_Weights

class_names=ResNet50_Weights.DEFAULT.meta["categories"]

root=Path(__file__).resolve().parent
official_source = Path(os.environ.get('ADAPTIVE_OFFICIAL_SRC', str(root/'adann'))).resolve()
sys.path.insert(0,str(official_source))
sys.path.insert(0,str(official_source/'models'))
from models.dynamic_deitS import dynamic_deitS

class ValidationDataset(Dataset):
    def __init__(self,rows):
        self.rows=rows
        self.transform=transforms.Compose([transforms.Resize(int(288/0.925),interpolation=transforms.InterpolationMode.BICUBIC),transforms.CenterCrop(288),transforms.ToTensor(),transforms.Normalize((0.485,0.456,0.406),(0.229,0.224,0.225))])
    def original(self,index):
        return Image.open(io.BytesIO(self.rows[index]['image']['bytes'])).convert('RGB')
    def __len__(self):
        return len(self.rows)
    def __getitem__(self,index):
        return self.transform(self.original(index)),int(self.rows[index]['label']),index

def wilson(correct,total):
    z=1.959963984540054
    p=correct/total
    denominator=1+z*z/total
    center=(p+z*z/(2*total))/denominator
    half=z*np.sqrt(p*(1-p)/total+z*z/(4*total*total))/denominator
    return [100*(center-half),100*(center+half)]

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--device',default='auto')
    parser.add_argument('--limit',type=int,default=0)
    parser.add_argument('--batch-size',type=int,default=16)
    parser.add_argument('--steps',type=int,default=4)
    args=parser.parse_args()
    warnings.filterwarnings('ignore',category=FutureWarning)
    warnings.filterwarnings('ignore',message='Default grid_sample')
    warnings.filterwarnings('ignore',message='CUDA is not available')
    torch.manual_seed(42)
    np.random.seed(42)
    torch.set_num_threads(6)
    device=('cuda' if torch.cuda.is_available() else 'cpu') if args.device=='auto' else args.device
    output=root/('results-'+device+('-'+str(args.limit) if args.limit else ''))
    output.mkdir(exist_ok=True)
    table=pq.read_table(root/'validation.parquet',columns=['image','label','id'])
    all_rows=table.to_pylist()
    if args.limit:
        generator=np.random.default_rng(42)
        chosen=sorted(generator.choice(len(all_rows),min(args.limit,len(all_rows)),replace=False).tolist())
        rows=[all_rows[i] for i in chosen]
    else:
        chosen=list(range(len(all_rows)))
        rows=all_rows
    data=ValidationDataset(rows)
    loader=DataLoader(data,batch_size=args.batch_size,shuffle=False,num_workers=0,pin_memory=device=='cuda')
    model=dynamic_deitS(seq_len=4,feature_in_chans=384,recover_n=5,remaining_blocks=4,glance_input_size=112,glance_net_depth=12,glance_net_mlp_ratio=4,glance_net_drop_path=0.1,focus_patch_size=112,focus_net_reg_size=160,focus_net_depth=12,focus_net_mlp_ratio=4,focus_net_drop_path=0.1,multi_cls_drop_path=0.1,policy_net_hidden_chans=128,policy_net_kernel_size=3,num_classes=1000)
    checkpoint=torch.load(root/'AdaptiveNN_ckpt.pth',map_location='cpu',weights_only=True)
    load_result=model.load_state_dict(checkpoint['model'],strict=True)
    print('WEIGHTS',load_result,flush=True)
    model.to(device).eval()
    stage_names=['glance']+['focus_'+str(i+1) for i in range(args.steps)]
    correct=np.zeros((len(stage_names),2),dtype=np.int64)
    predictions=[]
    durations=[]
    def sync():
        if device=='cuda':
            torch.cuda.synchronize()
    with torch.inference_mode():
        warm=data[0][0].unsqueeze(0).repeat(min(4,args.batch_size),1,1,1).to(device)
        for _ in range(2):
            with torch.autocast('cuda',enabled=device=='cuda'):
                model(warm,seq_l=args.steps)
        sync()
        if device=='cuda':
            torch.cuda.reset_peak_memory_stats()
        started=time.perf_counter()
        for images,targets,indices in loader:
            images=images.to(device)
            targets=targets.to(device)
            sync()
            t=time.perf_counter()
            with torch.autocast('cuda',enabled=device=='cuda'):
                result=model(images,seq_l=args.steps)
            sync()
            durations.append((len(targets),time.perf_counter()-t))
            outputs=result['x_glance']+result['x_focus']
            topk=[x.topk(5,dim=1).indices.cpu().tolist() for x in outputs]
            actions=[x.float().cpu().tolist() for x in result['actions']]
            target_list=targets.cpu().tolist()
            for j,(target,index) in enumerate(zip(target_list,indices.tolist())):
                record={'index':chosen[index],'id':int(rows[index]['id']),'label':target,'top5':{},'actions':[x[j] for x in actions]}
                for k,stage in enumerate(stage_names):
                    pred=topk[k][j]
                    record['top5'][stage]=pred
                    correct[k,0]+=pred[0]==target
                    correct[k,1]+=target in pred
                predictions.append(record)
            print('PROGRESS',len(predictions),'/',len(data),'top1',np.round(correct[:,0]/len(predictions)*100,2).tolist(),'elapsed',round(time.perf_counter()-started,1),flush=True)
        wall=time.perf_counter()-started
        benchmark={}
        for steps in sorted(set([2,args.steps])):
            if steps>args.steps:
                continue
            timings=[]
            for _ in range(8):
                sync()
                t=time.perf_counter()
                with torch.autocast('cuda',enabled=device=='cuda'):
                    model(warm,seq_l=steps)
                sync()
                timings.append(time.perf_counter()-t)
            benchmark[str(steps)]={'batch_size':len(warm),'median_batch_ms':float(np.median(timings)*1000),'median_ms_per_image':float(np.median(timings)*1000/len(warm)),'includes_auxiliary_full_image_focus_branch':True}
    total=len(data)
    metrics={stage:{'top1':float(correct[k,0]/total*100),'top5':float(correct[k,1]/total*100),'correct_top1':int(correct[k,0]),'top1_wilson95':wilson(correct[k,0],total)} for k,stage in enumerate(stage_names)}
    labels=Counter(int(x['label']) for x in rows)
    summary={'dataset':'Multimodal-Fatima/Imagenet1k_sample_validation','dataset_revision':None,'samples':total,'classes':len(labels),'samples_per_class':dict(sorted(labels.items())),'selection_seed':42,'selected_rows':chosen,'input_size':288,'crop_pct':0.925,'focus_patch_size':112,'glance_input_size':112,'max_focus_steps':args.steps,'model_architecture_steps':4,'classification_classes':1000,'weights_strict':str(load_result),'checkpoint_sha256':hashlib.file_digest((root/'AdaptiveNN_ckpt.pth').open('rb'),'sha256').hexdigest(),'official_commit':json.loads((root/'provenance.json').read_text(encoding='utf-8'))['official_commit'],'torch':torch.__version__,'device':device,'gpu':torch.cuda.get_device_name(0) if device=='cuda' else None,'batch_size':args.batch_size,'autocast':device=='cuda','model_forward_ms_per_image':sum(t for n,t in durations)*1000/total,'eval_wall_seconds':wall,'peak_allocated_vram_mb':torch.cuda.max_memory_allocated()/1024**2 if device=='cuda' else None,'metrics':metrics,'benchmark':benchmark,'limitations':['Public third-party ImageNet validation subset; not full 50000-image validation.','No model tuning or training. No original bounding boxes.','Official forward also computes an auxiliary full-image focus branch; reported latency includes it.']}
    glance=[x['top5']['glance'][0]==x['label'] for x in predictions]
    second=[x['top5']['focus_2'][0]==x['label'] for x in predictions]
    summary['two_focus_changes']={'corrected':sum(not a and b for a,b in zip(glance,second)),'regressed':sum(a and not b for a,b in zip(glance,second))}
    (output/'metrics.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    (output/'predictions.json').write_text(json.dumps(predictions),encoding='utf-8')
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
    print('FINAL',json.dumps({k:v for k,v in summary.items() if k not in ['samples_per_class','selected_rows']}),flush=True)
    print('OUTPUT',output,flush=True)

if __name__=='__main__':
    main()
