import concurrent.futures,csv,hashlib,io,json,os,re,sys,time,warnings
from collections import Counter
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
import requests
import torch
from PIL import Image
from torch.utils.data import Dataset,DataLoader
from torchvision import transforms
from torchvision.models import ResNet50_Weights
from full_validation_download import cache,download_shard,manifest

root=Path(__file__).resolve().parent
official_source = Path(os.environ.get('ADAPTIVE_OFFICIAL_SRC', str(root/'adann'))).resolve()
sys.path.insert(0,str(official_source))
sys.path.insert(0,str(official_source/'models'))
from models.dynamic_deitS import dynamic_deitS
output=root/'results-full-imagenet'
output.mkdir(exist_ok=True)
stages=['glance','focus_1','focus_2','focus_3','focus_4']
class_names=ResNet50_Weights.DEFAULT.meta['categories']

class ShardDataset(Dataset):
    def __init__(self,rows):
        self.rows=rows
        self.transform=transforms.Compose([transforms.Resize(int(288/0.925),interpolation=transforms.InterpolationMode.BICUBIC),transforms.CenterCrop(288),transforms.ToTensor(),transforms.Normalize((0.485,0.456,0.406),(0.229,0.224,0.225))])
    def __len__(self):
        return len(self.rows)
    def __getitem__(self,index):
        row=self.rows[index]
        value=row['image']
        raw=value['bytes'] if isinstance(value,dict) else value
        image=Image.open(io.BytesIO(raw)).convert('RGB')
        return self.transform(image),int(row['label']),index

def aggregate():
    predictions=[]
    duration=0.0
    shard_times=[]
    for index in range(14):
        path=output/f'shard-{index:02d}.json'
        if not path.exists():
            continue
        part=json.loads(path.read_text(encoding='utf-8'))
        assert part['dataset_revision']==manifest['revision']
        assert part['config']=={'input_size':288,'crop_pct':0.925,'focus_patch_size':112,'seq_l':4,'batch_size':64,'amp':True}
        predictions.extend(part['predictions'])
        duration+=part['forward_seconds']
        shard_times.append({'shard':index,'eval_seconds':part['eval_seconds'],'forward_seconds':part['forward_seconds']})
    if not predictions:
        return None
    count=len(predictions)
    metrics={}
    for stage in stages:
        one=sum(p['top5'][stage][0]==p['label'] for p in predictions)
        five=sum(p['label'] in p['top5'][stage] for p in predictions)
        metrics[stage]={'correct_top1':one,'correct_top5':five,'top1':100*one/count,'top5':100*five/count}
    labels=Counter(p['label'] for p in predictions)
    corrected=sum(p['top5']['glance'][0]!=p['label'] and p['top5']['focus_2'][0]==p['label'] for p in predictions)
    regressed=sum(p['top5']['glance'][0]==p['label'] and p['top5']['focus_2'][0]!=p['label'] for p in predictions)
    summary={'complete':count==50000 and len(shard_times)==14,'samples':count,'expected_samples':50000,'classes':len(labels),'samples_per_class':dict(sorted(labels.items())),'metrics':metrics,'two_focus_changes':{'corrected':corrected,'regressed':regressed},'model_forward_ms_per_image':1000*duration/count,'shard_times':shard_times,'dataset_repository':manifest['repository'],'dataset_revision':manifest['revision'],'source_shards':[{k:f[k] for k in ['path','size','rows','sha256']} for f in manifest['files']],'device':torch.cuda.get_device_name(0),'torch':torch.__version__,'batch_size':64,'amp':True,'input_size':288,'crop_pct':0.925,'focus_patch_size':112,'glance_input_size':112,'seq_l':4,'weights_strict':True,'official_forward_unchanged':True,'timing_includes_auxiliary_full_image_focus_branch':True}
    (output/'progress.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    if summary['complete']:
        assert len(labels)==1000 and set(labels.values())=={50},Counter(labels.values())
        assert len({(p['shard'],p['row']) for p in predictions})==50000
        summary['official_commit']=json.loads((root/'provenance.json').read_text(encoding='utf-8'))['official_commit']
        summary['checkpoint_sha256']=hashlib.file_digest((root/'AdaptiveNN_ckpt.pth').open('rb'),'sha256').hexdigest()
        summary['peak_allocated_vram_mb']=torch.cuda.max_memory_allocated()/1024**2
        (output/'metrics.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
        (output/'predictions.json').write_text(json.dumps(predictions),encoding='utf-8')
        with (output/'predictions.csv').open('w',newline='',encoding='utf-8-sig') as f:
            writer=csv.writer(f)
            writer.writerow(['shard','row','label','label_name']+[s+'_prediction' for s in stages]+[s+'_correct' for s in stages])
            for p in predictions:
                writer.writerow([p['shard'],p['row'],p['label'],class_names[p['label']]]+[class_names[p['top5'][s][0]] for s in stages]+[int(p['top5'][s][0]==p['label']) for s in stages])
    return summary

def verify_label_mapping():
    response=requests.get('https://datasets-server.huggingface.co/first-rows',params={'dataset':manifest['repository'],'config':'default','split':'train'},timeout=45)
    response.raise_for_status()
    feature=next(f for f in response.json()['features'] if f['name']=='label')
    names=feature['type']['names']
    response=requests.get('https://storage.googleapis.com/download.tensorflow.org/data/imagenet_class_index.json',timeout=45)
    response.raise_for_status()
    canonical=response.json()
    assert names==[canonical[str(i)][0] for i in range(1000)]
    (output/'label-mapping.json').write_text(json.dumps({'dataset_synsets':names,'canonical':canonical,'verified':True,'canonical_source':'https://storage.googleapis.com/download.tensorflow.org/data/imagenet_class_index.json'},indent=2),encoding='utf-8')
    print('LABEL_MAPPING_VERIFIED_1000_CLASSES',flush=True)

def main():
    completed=output/'metrics.json'
    if completed.exists() and json.loads(completed.read_text(encoding='utf-8')).get('complete'):
        print('ALREADY_COMPLETE',completed,flush=True)
        return
    warnings.filterwarnings('ignore',category=FutureWarning)
    warnings.filterwarnings('ignore',message='Default grid_sample')
    torch.manual_seed(42)
    np.random.seed(42)
    torch.set_num_threads(6)
    assert torch.cuda.is_available()
    assert manifest['rows']==50000
    verify_label_mapping()
    first=cache/Path(manifest['files'][0]['path']).name
    print('WAITING_FOR_FIRST_SHARD',flush=True)
    while not first.exists():
        time.sleep(5)
    model=dynamic_deitS(seq_len=4,feature_in_chans=384,recover_n=5,remaining_blocks=4,glance_input_size=112,glance_net_depth=12,glance_net_mlp_ratio=4,glance_net_drop_path=0.1,focus_patch_size=112,focus_net_reg_size=160,focus_net_depth=12,focus_net_mlp_ratio=4,focus_net_drop_path=0.1,multi_cls_drop_path=0.1,policy_net_hidden_chans=128,policy_net_kernel_size=3,num_classes=1000)
    loaded=model.load_state_dict(torch.load(root/'AdaptiveNN_ckpt.pth',map_location='cpu',weights_only=True)['model'],strict=True)
    assert not loaded.missing_keys and not loaded.unexpected_keys
    print('STRICT_WEIGHTS_VERIFIED',flush=True)
    model.cuda().eval()
    warm=torch.zeros(4,3,288,288,device='cuda')
    with torch.inference_mode(),torch.autocast('cuda'):
        model(warm,seq_l=4)
        model(warm,seq_l=4)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as prefetch:
        pending={}
        for index,record in enumerate(manifest['files']):
            path=first if index==0 else pending.pop(index).result()
            for upcoming in range(index+1,min(index+3,len(manifest['files']))):
                if upcoming not in pending:
                    pending[upcoming]=prefetch.submit(download_shard,manifest['files'][upcoming])
            saved=output/f'shard-{index:02d}.json'
            if saved.exists():
                print('RESUME_EVALUATED_SHARD',index,flush=True)
                continue
            print('EVALUATING_SHARD',index,record['rows'],flush=True)
            rows=pq.read_table(path).to_pylist()
            assert len(rows)==record['rows']
            loader=DataLoader(ShardDataset(rows),batch_size=64,shuffle=False,num_workers=0,pin_memory=True)
            predictions=[]
            forward_time=0.0
            started=time.perf_counter()
            with torch.inference_mode():
                for images,targets,indices in loader:
                    images=images.cuda()
                    torch.cuda.synchronize()
                    t=time.perf_counter()
                    with torch.autocast('cuda'):
                        result=model(images,seq_l=4)
                    torch.cuda.synchronize()
                    forward_time+=time.perf_counter()-t
                    top5=[x.topk(5,dim=1).indices.cpu().tolist() for x in result['x_glance']+result['x_focus']]
                    actions=[a.float().cpu().tolist() for a in result['actions']]
                    for j,(label,row_index) in enumerate(zip(targets.tolist(),indices.tolist())):
                        predictions.append({'shard':index,'row':row_index,'label':label,'top5':{s:top5[k][j] for k,s in enumerate(stages)},'actions':[a[j] for a in actions]})
            part={'shard':index,'dataset_revision':manifest['revision'],'config':{'input_size':288,'crop_pct':0.925,'focus_patch_size':112,'seq_l':4,'batch_size':64,'amp':True},'forward_seconds':forward_time,'eval_seconds':time.perf_counter()-started,'predictions':predictions}
            saved.write_text(json.dumps(part),encoding='utf-8')
            summary=aggregate()
            print('SHARD_COMPLETE',index,'TOTAL',summary['samples'],'TOP1',[round(summary['metrics'][s]['top1'],3) for s in stages],flush=True)
            del rows,loader,result,images,predictions,part
    summary=aggregate()
    assert summary['complete']
    print('FINAL_COMPLETE',json.dumps({k:v for k,v in summary.items() if k not in ['samples_per_class','source_shards','shard_times']}),flush=True)

if __name__=='__main__':
    main()
