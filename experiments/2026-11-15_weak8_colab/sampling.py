"""Matched CNN continuation: uniform versus sqrt-population class sampling.
Same architecture/start checkpoint/eligible100k pool/steps; no new labels.
"""
from pathlib import Path
import argparse,json,time,math,hashlib,shutil
import numpy as np,torch
from torch import nn
from torch.nn import functional as F
from core import metric,calibration,setup,dump
from experiment import load,probe,neural
from fit_bias import fit
H=Path(__file__).resolve().parent;C=53
@torch.inference_mode()
def infer(m,d,ix):
    m.eval();z=np.empty((len(ix),C),'f4')
    for lo in range(0,len(ix),1024):z[lo:lo+1024]=m(torch.as_tensor(np.array(d['X'][ix[lo:lo+1024]],dtype='f4'),device='cuda')).cpu().numpy()
    return z
def choose(cz,vz,cy,vy,prior,q):
    initial=np.array(calibration(cz,cy,prior,q)['bias'],dtype='f4');b,_=fit(cz,cy,initial);rows=[]
    for strength in [0.,.5,1.]:
        bias=initial+strength*(b-initial);m=metric(vy,(vz+bias).argmax(1));rows.append(dict(shrink=strength,bias=bias.tolist(),macro_f1=m['macro_f1'],accuracy=m['accuracy'],f1=m['f1']))
    return max(rows,key=lambda r:(r['macro_f1'],-r['shrink']))
def main():
    p=argparse.ArgumentParser();p.add_argument('--arm',required=True);p.add_argument('--sampling',choices=['uniform','sqrt'],required=True);p.add_argument('--pool',choices=['train','train_augmented'],default='train');p.add_argument('--steps',type=int,choices=[8000,16000],default=8000);p.add_argument('--seed',type=int,default=8915);p.add_argument('--prefix');p.add_argument('--fixed-final',action='store_true');a=p.parse_args();assert torch.cuda.is_available();setup(2)
    seed=a.seed;steps=a.steps;kind=a.prefix or 'continued_'+a.sampling;name=kind+'_'+a.arm;out=H/'runs'/name;out.mkdir(exist_ok=True,parents=True);assert not (out/'complete.json').exists();start=time.monotonic()
    d=load(a.pool);ix=np.load(H/'data'/a.pool/('cap100000.npy' if a.pool=='train' else 'all.npy'));x=np.asarray(d['X'][ix],dtype='f4');y=np.asarray(d['y'][ix],dtype='i8');buckets=[np.flatnonzero(y==c) for c in range(C)]
    prior=np.array(json.loads((H/'data/train/manifest.json').read_text())['train_population'],dtype='f8');prior/=prior.sum();q=np.full(C,1/C) if a.sampling=='uniform' else np.sqrt(prior)/np.sqrt(prior).sum()
    cal=load('calibration');val=load('selection');ci=probe(cal);vi=probe(val);cy=cal['y'][ci];vy=val['y'][vi]
    cp=H/'assets'/f'position_{a.arm}.pt';config=torch.load(cp,map_location='cpu',weights_only=True)['config'];m=neural(a.arm,'position');torch.manual_seed(seed);rng=np.random.default_rng(seed)
    opt=torch.optim.AdamW(m.parameters(),lr=5e-5,weight_decay=.01)
    dump(out/'protocol.json',dict(**vars(a),scope='packet',batch=128,lr=5e-5,weight_decay=.01,train_rows=len(ix),train_ids_sha256=hashlib.sha256(np.asarray(d['id'][ix],dtype='<i8').tobytes()).hexdigest(),starting_checkpoint_sha256=hashlib.file_digest(cp.open('rb'),'sha256').hexdigest(),sample_prior=q.tolist(),architecture='unchanged positionCNN',source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),confirmation_accessed=False))
    best=-1;history=[];order=hashlib.sha256();label_order=hashlib.sha256()
    for step in range(1,steps+1):
        m.train();labels=np.minimum(np.searchsorted(np.cumsum(q),rng.random(128)),C-1);label_order.update(labels.tobytes());u=rng.random(128);rows=np.array([buckets[c][min(int(v*len(buckets[c])),len(buckets[c])-1)] for c,v in zip(labels,u)]);order.update(ix[rows].tobytes())
        xx=torch.as_tensor(x[rows],device='cuda');yy=torch.as_tensor(y[rows],device='cuda');opt.param_groups[0]['lr']=5e-5*min(1,step/500)*(.01+.99*(1+math.cos(math.pi*step/steps))/2)
        opt.zero_grad(set_to_none=True);loss=F.cross_entropy(m(xx),yy);loss.backward();norm=nn.utils.clip_grad_norm_(m.parameters(),5);opt.step()
        if step%1000==0:
            assert torch.isfinite(loss) and torch.isfinite(norm);print('SAMPLING_TRAIN',name,step,float(loss.detach()),round(time.monotonic()-start,1),flush=True)
        if step%4000==0:
            cz=infer(m,cal,ci);vz=infer(m,val,vi);b=calibration(cz,cy,prior,q)['bias'];score=metric(vy,(vz+np.array(b)).argmax(1))['macro_f1'];history.append(dict(step=step,macro_f1=score));print('SAMPLING_VALID',name,step,score*100,flush=True)
            if (a.fixed_final and step==steps) or (not a.fixed_final and score>best):
                best=score;torch.save(dict(config={**config,'continuation_sampling':a.sampling,'continuation_pool':a.pool,'additional_steps':step},state={k:v.detach().cpu() for k,v in m.state_dict().items()}),out/'model.pt');np.save(out/'calibration_probe.npy',cz);np.save(out/'selection_probe.npy',vz)
    cz=np.load(out/'calibration_probe.npy');vz=np.load(out/'selection_probe.npy');selected=choose(cz,vz,cy,vy,prior,q);selected.update(cnn=kind,tree_weight=0.)
    shutil.copy2(out/'model.pt',H/'assets'/f'{kind}_{a.arm}.pt')
    dump(H/'cache'/f'baseline_{kind}_{a.arm}.json',selected)
    for split in ['calibration','selection']:shutil.copy2(out/f'{split}_probe.npy',H/'cache'/f'{split}_{kind}_{a.arm}.npy')
    dump(out/'complete.json',dict(selected=selected,history=history,batch_order_sha256=order.hexdigest(),label_order_sha256=label_order.hexdigest(),elapsed=time.monotonic()-start,confirmation_accessed=False))
    print('SAMPLING_DONE',name,selected['macro_f1']*100,flush=True)
if __name__=='__main__':main()
