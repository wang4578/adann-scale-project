"""Frozen visual backbone, official four-step AdaptiveNN policy and PPO reward.
Run under SCI21/a6000/runs/q1/ppo. No training on ImageNet validation labels.
"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import argparse
import json
import math
import sys
import time
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from torchvision import transforms

ROOT=Path.home()/'SCI21'
OFFICIAL=ROOT/'official'
sys.path[:0]=[str(OFFICIAL/'models'),str(OFFICIAL)]
from models.dynamic_deitS import dynamic_deitS

WEIGHTS=ROOT/'a6000/AdaptiveNN_ckpt.pth'
V2=Path.home()/'adaptiveNN-scale/runs/architecture-v2'
VAL=ROOT/'a6000/imagenet'
CONFIG=dict(seq_len=4,feature_in_chans=384,recover_n=5,remaining_blocks=4,
            glance_input_size=112,glance_net_depth=12,glance_net_mlp_ratio=4,
            glance_net_drop_path=.1,focus_patch_size=112,focus_net_reg_size=160,
            focus_net_depth=12,focus_net_mlp_ratio=4,focus_net_drop_path=.1,
            multi_cls_drop_path=.1,policy_net_hidden_chans=128,policy_net_kernel_size=3,num_classes=1000)
SEEDS=[73,107,191]
TRANSFORM=transforms.Compose([transforms.Resize(311,interpolation=transforms.InterpolationMode.BICUBIC),
    transforms.CenterCrop(288),transforms.ToTensor(),
    transforms.Normalize((.485,.456,.406),(.229,.224,.225))])


def digest(path):
    import hashlib
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def metadata():
    checks={
      OFFICIAL/'models/dynamic_deitS.py':'5496cb8287fb0df696967b111fd9e255cde8bec717179f2f44b8cf703771fe5b',
      OFFICIAL/'engine_ppo.py':'efbe633ddb45394ff60f6b1c6438313e93c89574c1b532faa7d1bf126c43c567',
      WEIGHTS:'b7413f83fb5b99aeba76ff60c66c3049c6c4f4232c6f530e5e414ee214b2a316',
      V2/'training-index.json':'082b7a7d1012cc2b0392c09408e69e5d190730a6fff518352a98202e2dd1362e',
      VAL/'validation-index.jsonl':'c9313880477c7ad221b891573fda286e015b0c60d8543a39916987185ee33365'}
    for k,h in checks.items():
        assert digest(k)==h,str(k)
    return dict(sha=digest(Path(__file__)),verified={k.name:h for k,h in checks.items()},
                torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),
                seeds=SEEDS,epochs=2,batch=80,collect_batches=10,ppo_epochs=5,lr=1e-5,weight_decay=.05,
                sigma=[.25,.10],gamma=.5,gae=.84,eps=.2,adv_norm=True,entropy=.01,eval_batch=128)


def data():
    pool=json.loads((V2/'training-index.json').read_text())
    groups=[[] for _ in range(1000)]
    for r in pool:
        groups[r['class_index']].append(r)
    train,hold=[],[]
    for g in groups:
        assert len(g)==10
        g.sort(key=lambda x:x['sha256'])
        train.extend(g[:8])
        hold.extend(g[8:])
    assert len({r['sha256'] for r in train+hold})==10000
    val=[json.loads(x) for x in (VAL/'validation-index.jsonl').read_text().splitlines()]
    assert len(val)==50000 and len(set(r['validation_id'] for r in val))==50000
    return train,hold,sorted(val,key=lambda r:r['validation_id'])


def read(file):
    with Image.open(file) as im:
        return TRANSFORM(im.convert('RGB'))


def batches(root,rows,size,pool):
    def get(chunk):
        return (torch.stack(list(pool.map(read,[root/r['relative_path'] for r in chunk]))),
                torch.tensor([r['class_index'] for r in chunk]))
    with ThreadPoolExecutor(1) as async_pool:
        future=async_pool.submit(get,rows[:size])
        for start in range(0,len(rows),size):
            x,y=future.result()
            if start+size<len(rows):
                future=async_pool.submit(get,rows[start+size:start+2*size])
            yield x.cuda(),y.cuda()


def init(state):
    model=dynamic_deitS(**CONFIG).eval()
    model.load_state_dict(state,strict=True)
    model.requires_grad_(False)
    return model.cuda()


def policy(name):
    return 'policy_net_patch' in name


@torch.no_grad()
def rollout(model,x,y,std):
    # Switch only the parent's stochastic action branch on. Submodules stay in eval mode.
    model.training=True
    try:
        with torch.autocast('cuda'):
            d=model(x,seq_l=4,ppo_std_this_iter=std)
    finally:
        model.training=False
    ce=torch.stack([F.cross_entropy(v.float(),y,reduction='none') for v in d['x_glance']+d['x_focus']],1)
    return dict(states=torch.stack(d['states'],1),actions=torch.stack(d['actions'],1),
                oldlog=torch.cat(d['actions_logprobs'],1),v=torch.cat(d['_state_values'],1).float(),
                rewards=ce[:,:-1]-ce[:,1:])


def gae(rewards,v):
    a=torch.zeros_like(rewards)
    last=0.
    for t in reversed(range(4)):
        future=v[:,t+1] if t<3 else 0.
        last=rewards[:,t]+.5*future-v[:,t]+.5*.84*last
        a[:,t]=last
    return (a-a.mean())/(a.std()+1e-8),a+v


def update(model,opt,records,std):
    d={k:torch.cat([r[k] for r in records]) for k in records[0]}
    a,returns=gae(d['rewards'],d['v'])
    actions=d['actions']
    metrics=dict(reward=d['rewards'].mean(0).tolist(),std=std,
                 boundary=float(((actions==0)|(actions==1)).any(-1).float().mean()))
    track=[]
    for j in range(5):
        ids=torch.randperm(len(a),device='cuda')
        log,val,ent=model(old_states=d['states'].unbind(1),old_actions=actions.unbind(1),seq_l=4,
                          flag='evaluate_policy_net',batch_index=ids,ppo_std_this_iter=std)
        delta=log-d['oldlog'][ids]
        ratio=delta.exp()
        surrogate=torch.minimum(ratio*a[ids],ratio.clamp(.8,1.2)*a[ids])
        actor=-surrogate.mean()
        critic=F.mse_loss(val.float(),returns[ids])
        loss=actor+critic-.01*ent.mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],
                                             float('inf'),error_if_nonfinite=True)
        opt.step()
        track.append(dict(actor=float(actor.detach()),mse=float(critic.detach()),grad_norm=float(norm),
                      kl=float((ratio.detach()-1-delta.detach()).mean()),
                      clip=float(((ratio.detach()-1).abs()>.2).float().mean())))
    metrics['steps']=track
    return metrics


def train(seed,state,rows,pool,out,smoke):
    model=init(state)
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    params=[v.requires_grad_(True) for k,v in model.named_parameters() if policy(k)]
    opt=torch.optim.AdamW([dict(params=[p for p in params if p.ndim>1],weight_decay=.05),
                           dict(params=[p for p in params if p.ndim<=1],weight_decay=0.)],lr=1e-5)
    print('train',seed,sum(p.numel() for p in params),flush=True)
    history=[]
    start=time.time()
    for epoch in range(2):
        order=rng.permutation(len(rows))
        stream=batches(V2,[rows[i] for i in order[:800 if smoke else len(order)]],80,pool)
        records=[]
        for i,(x,y) in enumerate(stream):
            std=.10+.075*(1+math.cos(math.pi*len(history)/19))
            records.append(rollout(model,x,y,std))
            if len(records)==10:
                stats=update(model,opt,records,std)
                history.append(stats)
                records.clear()
                print(seed,epoch+1,len(history),'kl',stats['steps'][-1]['kl'],'clip',stats['steps'][-1]['clip'],flush=True)
        if smoke:
            break
    ss=model.state_dict()
    for k,t in ss.items():
        if not policy(k):
            assert torch.equal(t.cpu(),state[k]),k
    selected={k:v.detach().cpu() for k,v in ss.items() if policy(k)}
    assert any(not torch.equal(t,state[k]) for k,t in selected.items() if 'stateV' not in k)
    torch.save(selected,out/f'policy-{seed}.pt')
    (out/f'train-{seed}.json').write_text(json.dumps(dict(history=history,seconds=time.time()-start,
          params=sum(p.numel() for p in params),frozen_verified=True,
          policy_sha=digest(out/f'policy-{seed}.pt')),allow_nan=False,indent=2))


@torch.inference_mode()
def evaluate(state,hold,val,pool,out,seeds,smoke):
    models=[init(state)]
    for seed in seeds:
        ss=torch.load(out/f'policy-{seed}.pt',map_location='cpu',weights_only=True)
        assert set(ss)=={k for k in state if policy(k)}
        assert json.loads((out/f'train-{seed}.json').read_text())['policy_sha']==digest(out/f'policy-{seed}.pt')
        models.append(init({**state,**ss}))
    for split,root,rows in [('v2',V2,hold),('imagenet',VAL,val)]:
        if smoke:
            rows=rows[:128]
        path=out/split
        path.mkdir(exist_ok=True)
        for b,(x,y) in enumerate(batches(root,rows,128,pool)):
            start=b*128
            file=path/f'part-{start:05}.npz'
            if file.exists():
                continue
            pred,ce,xy=[],[],[]
            for model in models:
                with torch.autocast('cuda'):
                    result=model(x,seq_l=4)
                scores=torch.stack(result['x_glance']+result['x_focus'],1).float()
                pred.append(scores.topk(5,2).indices)
                ce.append(-scores.log_softmax(-1).gather(2,y[:,None,None].expand(-1,5,1)).squeeze(2))
                xy.append(torch.stack(result['actions'],1))
            p=torch.stack(pred,1).short()
            loss=torch.stack(ce,1)
            assert torch.equal(p[:,:,0],p[:,:1,0].expand_as(p[:,:,0]))
            assert torch.equal(loss[:,:,0],loss[:,:1,0].expand_as(loss[:,:,0]))
            ids=[r['validation_id'] if split=='imagenet' else r['sha256'] for r in rows[start:start+128]]
            with file.with_suffix('.tmp').open('wb') as f:
                np.savez_compressed(f,ids=ids,labels=y.cpu().numpy(),top5=p.cpu().numpy(),
                       ce=loss.cpu().numpy(),xy=torch.stack(xy,1).cpu().numpy())
            file.with_suffix('.tmp').replace(file)
            if b%25==0:
                print(split,start+len(x),len(rows),flush=True)
        print('finished',split,len(rows),flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(73)
    cfg=metadata()
    cfg['smoke']=args.smoke
    args.out.mkdir(exist_ok=True,parents=True)
    lock=args.out/'config.json'
    if lock.exists():
        assert json.loads(lock.read_text())==cfg
    else:
        lock.write_text(json.dumps(cfg,indent=2))
    state=torch.load(WEIGHTS,weights_only=True,map_location='cpu')['model']
    rows,hold,val=data()
    seeds=SEEDS[:1] if args.smoke else SEEDS
    with ThreadPoolExecutor(4) as pool:
        for seed in seeds:
            if not (args.out/f'train-{seed}.json').exists():
                train(seed,state,rows,pool,args.out,args.smoke)
        evaluate(state,hold,val,pool,args.out,seeds,args.smoke)


if __name__=='__main__':
    main()
