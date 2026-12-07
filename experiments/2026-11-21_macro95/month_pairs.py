"""Matched cross-entropy and cross-month contrastive heads on a frozen encoder."""
import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from train import CACHE, SOURCE, EXPERIMENTS, HERE, LABELS, Rows, corrections, decide, metric, read
from reference import mem_delta

sys.path.insert(0, str(EXPERIMENTS/'2026-11-19_app_classifier'))
from models import Predictor, setup, stats69

OUT = HERE/'month_pairs'
OUT.mkdir(exist_ok=True)
WORK = Path(tempfile.gettempdir())/'capstone-macro95-monthpairs-211195'
WORK.mkdir(exist_ok=True)
SEED = 921195


class Head(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.project = nn.Sequential(nn.LayerNorm(width),nn.Linear(width,256),nn.GELU(),nn.Linear(256,96))
        self.centers = nn.Parameter(torch.randn(53,4,96))
    def forward(self,x):
        z = F.normalize(self.project(x),dim=1)
        cos = (z @ F.normalize(self.centers,dim=2).flatten(0,1).T).reshape(-1,53,4)
        logits = torch.logsumexp(28*cos,2)
        return z,logits


@torch.inference_mode()
def encode(net,x,s):
    h = net.base.features(torch.as_tensor(x,dtype=torch.float32))
    p = net.packet(h)
    f = net.metadata(torch.from_numpy(stats69(s,'with_ipt')))
    a = net.base.head[:-1](h)
    r = net.residual[:-1](torch.cat((p,f),1))
    return torch.cat((a,p,f,r),1).numpy()


def write_embeddings(name,x,s,ix,net):
    path=WORK/(name+'.npy')
    out=np.lib.format.open_memmap(path,'w+',dtype='f2',shape=(len(ix),768))
    for lo in range(0,len(ix),512):
        rows=ix[lo:lo+512]
        out[lo:lo+len(rows)]=encode(net,x[rows],s[rows])
    out.flush()
    return out


def prepare():
    setup(3)
    net=Predictor('whole_flow_with_ipt', version='new').cnn.eval()
    orig=EXPERIMENTS/'2026-11-15_target90_colab/large'
    ids=read(orig,'train_cap100000')
    y=read(orig,'y')[ids]
    month=read(orig,'month')[ids]
    rng=np.random.default_rng(SEED)
    buckets=[]
    for c in range(53):
        for mo in np.unique(month):
            keep=ids[(y==c)&(month==mo)]
            if len(keep):
                buckets.append(rng.choice(keep,min(320,len(keep)),replace=False))
    selected=np.sort(np.concatenate(buckets))
    write_embeddings('train',read(orig,'X'),read(orig,'flowstats37'),selected,net)
    np.savez(WORK/'train_info.npz',y=read(orig,'y')[selected],month=read(orig,'month')[selected])
    val_ix=read(CACHE/'valid','ix')
    write_embeddings('valid',read(SOURCE/'selection','X'),read(SOURCE/'selection','s'),val_ix,net)
    print('Embedded',len(selected),'training and',len(val_ix),'validation flows.',flush=True)


def train_heads():
    setup(3)
    with np.load(WORK/'train_info.npz') as saved:
        y,months=saved['y'],saved['month']
    feat=torch.as_tensor(np.asarray(read(WORK,'train')).astype('f4'))
    pools=[[np.flatnonzero((y==c)&(months==m)) for m in np.unique(months[y==c])] for c in range(53)]
    assert all(len(group)>1 for group in pools)
    rng=np.random.default_rng(SEED)
    # Two genuine samples per label from different months, with identical batches
    # and initial weights in both arms. Labels occur once per pair in this batch.
    batches=[]
    for _ in range(1800):
        idx=[]
        for c in rng.choice(53,32,replace=False):
            a,b=rng.choice(len(pools[c]),2,replace=False)
            idx.extend([rng.choice(pools[c][a]),rng.choice(pools[c][b])])
        batches.append(np.asarray(idx))
    for name,alpha in [('ce',0.),('cross_month',.15)]:
        torch.manual_seed(SEED)
        net=Head(768)
        opt=torch.optim.AdamW(net.parameters(),lr=.0008,weight_decay=.01)
        schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,len(batches),eta_min=.00004)
        for batch in batches:
            label=torch.as_tensor(y[batch],dtype=torch.long)
            emb,logit=net(feat[batch])
            loss=F.cross_entropy(logit,label)
            if alpha:
                sim=emb @ emb.T
                negative=sim.masked_fill(label[:,None]==label[None,:],-2).max(1).values
                positive=sim[torch.arange(len(batch)),torch.arange(len(batch))^1]
                loss=loss+alpha*F.softplus((negative-positive+.12)/.12).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            schedule.step()
        torch.save(net.state_dict(),OUT/(name+'.pt'))
    meta=dict(seed=SEED,train_rows=len(y),updates=len(batches),pairs_per_batch=32,
              capped_per_service_month=320,backbone='frozen original whole-flow CNN',
              eligibility='at least +0.15 percentage points over the reference-trained head on validation')
    (OUT/'fit.json').write_text(json.dumps(meta,indent=2)+'\n')
    print('Fitted both heads.',flush=True)


@torch.inference_mode()
def select():
    setup(3)
    valid=Rows('valid')
    lock=json.loads((HERE/'selected.json').read_text())
    choice=lock['choice']
    initial=choice['class_weight']*corrections(valid)+choice['reference_weight']*mem_delta(valid)
    baseline=metric(valid.y,decide(valid,initial,(1,choice['utility']),lock['base']))['macro_f1']
    prior=np.asarray(lock['base']['support'],dtype='f4')
    lp=torch.from_numpy(np.log(prior/prior.sum()))
    emb=read(WORK,'valid')
    rows=[]
    for name in ('ce','cross_month'):
        net=Head(emb.shape[1]).eval()
        net.load_state_dict(torch.load(OUT/(name+'.pt'),weights_only=True,map_location='cpu'))
        full=np.empty_like(valid.odds)
        for lo in range(0,len(emb),1024):
            sl=slice(lo,lo+1024)
            _,l=net(torch.from_numpy(emb[sl].astype('f4')))
            lp_all=F.log_softmax(l+lp,dim=1)
            odds=lp_all-torch.log((-torch.expm1(lp_all)).clamp_min(1e-7))
            full[sl]=np.take_along_axis(odds.numpy(),valid.top[sl],axis=1)
        for w in (0.,.10,.25,.50):
            delta=(1-w)*initial+w*(full-valid.odds)
            m=metric(valid.y,decide(valid,delta,(1,choice['utility']),lock['base']))
            rows.append(dict(model=name,weight=w,macro_f1=m['macro_f1'],accuracy=m['accuracy']))
    best=max(rows,key=lambda r:r['macro_f1'])
    result=dict(baseline=baseline,options=rows,best=best,advances=best['macro_f1']>=baseline+.0015)
    (OUT/'validation.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['prepare','train_heads','select'])
    globals()[parser.parse_args().stage]()
