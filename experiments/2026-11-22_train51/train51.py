"""Fit a 51-output packet CNN and joint flow model with the baseline recipe."""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parent
EXP=ROOT.parent
RECIPE=EXP/'2026-11-21_widehead_final'
SOURCE=Path(os.environ.get('MERGED51_INPUT',EXP/'2026-11-18_final_headtohead'))
TARGET=EXP/'2026-11-15_target90_colab'
sys.path.insert(0,str(RECIPE))
import core
from context_model import ContextClassifier
from features import features

P=json.loads((RECIPE/'protocol.json').read_text())
LABELS=P['cohorts']['all53']['classes']
BG={'default-background','facebook-background','google-background'}
NAMES=[label for label in LABELS if label not in BG]+['other']
MAP=np.array([50 if label in BG else NAMES.index(label) for label in LABELS],dtype='i8')
assert len(NAMES)==51 and np.sum(MAP==50)==3

def read(folder,name):
    return np.load(folder/(name+'.npy'),mmap_mode='r')

def dump(path,obj):
    core.dump(path,obj)

def population():
    counts=np.bincount(MAP,weights=P['train_population'],minlength=51)
    return counts/counts.sum()

def save_weights(model,file):
    tmp=file.with_suffix('.tmp')
    torch.save({k:v.detach().cpu() for k,v in model.state_dict().items()},tmp)
    tmp.replace(file)

def make_model(seed,joint):
    core.C=51
    if joint:
        config=dict(P['base'],seed=seed,num_class=51,context_scope='stats',context_seed=8916+seed-815)
        return ContextClassifier(config,'with_ipt')
    return core.Classifier(seed,'with_ipt','position','public','train')

@torch.inference_mode()
def infer(model,device,x,indices,s=None,batch_size=512):
    model.eval()
    scores=np.empty((len(indices),51),'f4')
    for i in range(0,len(indices),batch_size):
        at=indices[i:i+batch_size]
        xx=torch.as_tensor(x[at],dtype=torch.float32,device=device)
        if s is None:
            pred=model(xx)
        else:
            f=features(None,s[at],'with_ipt','stats')
            pred=model(xx,torch.as_tensor(f,device=device))
        scores[i:i+len(at)]=pred.detach().cpu().numpy()
    return scores

def train_stage(out,seed,joint,device,steps,eval_every):
    stage='joint' if joint else 'base'
    if (out/(stage+'.json')).is_file() and (out/(stage+'.pt')).is_file():
        return
    core.setup(4)
    torch.manual_seed(8916+seed-815 if joint else seed)
    model=make_model(seed,joint)
    if joint:
        model.base.load_state_dict(torch.load(out/'base.pt',map_location='cpu',weights_only=True))
    model.to(device)
    batchsize=128
    x=read(SOURCE/'train','X')
    s=read(SOURCE/'train','s')
    original=read(SOURCE/'train','y')
    limit=len(original) if joint else P['base_n']
    y=MAP[original[:limit]]
    prior=population()
    sample=prior**(.5 if joint else 0)
    sample/=sample.sum()
    counts=np.bincount(y,minlength=51)
    assert counts.min()>0 and counts[50]==np.isin(original[:limit],np.flatnonzero(MAP==50)).sum()
    order=np.argsort(y,kind='stable')
    starts=np.cumsum(counts)-counts
    lr=5e-5 if joint else P['base']['lr']
    if joint:
        params=[dict(params=model.base.parameters(),lr=lr),dict(params=list(model.packet.parameters())+list(model.metadata.parameters())+list(model.residual.parameters()),lr=.0005)]
    else:
        params=model.parameters()
    opt=torch.optim.AdamW(params,lr=lr,weight_decay=.01)
    rng=np.random.default_rng(8916+seed-815 if joint else seed)
    history=[]
    if not joint:
        if os.environ.get('MERGED51_INPUT'):
            valid_x=read(SOURCE/'base_valid','X')
            valid_ix=np.arange(len(valid_x))
            valid_y=MAP[read(SOURCE/'base_valid','y')]
            cal_x=read(SOURCE/'calibration','X')
            cal_ix=np.flatnonzero(read(SOURCE/'calibration','basecal'))
            cal_y=MAP[read(SOURCE/'calibration','y')[cal_ix]]
        else:
            valid_x=read(TARGET/'data','X')
            valid_ix=read(TARGET/'data','selection_probe')
            valid_y=MAP[read(TARGET/'data','y')[valid_ix]]
            cal_x=valid_x
            cal_ix=read(TARGET/'data','calibration_probe')
            cal_y=MAP[read(TARGET/'data','y')[cal_ix]]
    rate_steps=np.arange(1,steps+1)
    schedule=np.minimum(1.,rate_steps/500.)*(.01+.99*(1+np.cos(np.pi*rate_steps/steps))/2)
    start=time.monotonic();best=-1.;batch_hash=hashlib.sha256()
    for step in range(1,steps+1):
        if (step-1)%100==0:
            model.train()
            n=min(100,steps-step+1)
            u=rng.random((n,2,batchsize))
            cats=np.minimum(np.searchsorted(np.cumsum(sample),u[:,0],side='right'),50)
            indices=order[starts[cats]+(u[:,1]*counts[cats]).astype('i8')]
            batch_hash.update(indices.tobytes())
            flat=indices.ravel()
            bx=torch.as_tensor(x[flat].astype('f4'),device=device).reshape(n,batchsize,3,30)
            by=torch.as_tensor(y[flat],device=device).reshape(n,batchsize)
            if joint:
                bf=torch.as_tensor(features(None,s[flat],'with_ipt','stats'),device=device).reshape(n,batchsize,69)
        k=(step-1)%100
        for group,peak in zip(opt.param_groups,([lr,.0005] if joint else [lr])):
            group['lr']=float(peak*schedule[step-1])
        opt.zero_grad(set_to_none=True)
        outputs=model(bx[k],bf[k]) if joint else model(bx[k])
        loss=F.cross_entropy(outputs,by[k])
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
        opt.step()
        if step==10 or step%500==0:
            print(seed,stage,step,'loss',round(loss.item(),5),'elapsed',round(time.monotonic()-start,1),flush=True)
            assert np.isfinite(loss.item()) and np.isfinite(norm.item())
        if not joint and (step%eval_every==0 or step==steps):
            c=infer(model,device,cal_x,cal_ix)
            bias=core.calibration(c,cal_y,prior,sample)['bias']
            v=infer(model,device,valid_x,valid_ix)
            score=core.metric(valid_y,(v+np.array(bias)).argmax(1))['macro_f1']
            history.append(dict(step=step,macro_f1=score))
            print(seed,'validation',step,score,flush=True)
            if score>best:
                best=score;save_weights(model,out/'base.pt')
    if joint:
        save_weights(model,out/'joint.pt')
    dump(out/(stage+'.json'),dict(seed=seed,steps=steps,train_rows=limit,support=counts.tolist(),history=history,
                                sample_prior=sample.tolist(),batch_order_sha256=batch_hash.hexdigest(),device=device,
                                seconds=time.monotonic()-start))
    print('Finished',seed,stage,flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--device',default='mps')
    ap.add_argument('--seed',type=int,default=815)
    args=ap.parse_args()
    out=ROOT/str(args.seed);out.mkdir(exist_ok=True)
    dump(ROOT/'labels.json',dict(labels=NAMES,original_labels=LABELS,mapping=MAP.tolist()))
    train_stage(out,args.seed,False,args.device,48000,8000)
    train_stage(out,args.seed,True,args.device,16000,8000)
