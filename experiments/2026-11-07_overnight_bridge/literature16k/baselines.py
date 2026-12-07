"""Re-estimate paper PPI and 16-stat tabular comparators on identical 16k paired training rows."""
import argparse
import hashlib
import importlib.util
import sys
import time
from pathlib import Path
import numpy as np
import torch
import lightgbm as lgb
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
D=HERE.parent
ROOT=D.parents[1]
sys.path.insert(0,str(D/'paired_five'))
import fit as paired
sys.path.insert(0,str(D/'review'))
import populations as ds
BENCH=ROOT/'side_experiments/2026-11-05_all_services/benchmark'
SCHOOL=ROOT/'experiments/2026-10-30_midterm_restart'
sys.path[:0]=[str(BENCH),str(SCHOOL)]
from baseline_models import PaperCNN
# Load the school module under a unique name. Its data module supplies only ROOT/digest.
spec=importlib.util.spec_from_file_location('school_statistics',SCHOOL/'models.py')
stats_module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(stats_module)
statistics=stats_module.statistics
SEEDS=paired.SEEDS

def freeze():
    files=[Path(__file__),HERE/'PLAN.md',D/'paired_five/design.json',SCHOOL/'models.py',SCHOOL/'config.json',
           BENCH/'baseline_models.py',ROOT/'experiments/2026-11-06_mixed20_paired_final/review/tabular_baseline/model_cost.csv']
    record={'files':{str(f.relative_to(ROOT)):ds.sha(f) for f in files},'seeds':list(SEEDS)}
    dest=HERE/'design.json'
    if dest.exists():assert ds.read(dest)==record
    else:ds.dump(dest,record)

def train(seed):
    x,y,ids=paired.data('q116000',seed)
    folder=HERE/f's{seed}'
    folder.mkdir(exist_ok=True)
    rec=folder/'training.json'
    if rec.exists():
        for f,h in ds.read(rec)['checkpoints'].items():assert ds.sha(folder/f)==h
        return
    begin=time.monotonic()
    torch.manual_seed(seed+10000)
    model=PaperCNN(20,0)
    model.preprocess.fit(x)
    xx=torch.from_numpy(x);yy=torch.from_numpy(y)
    g=torch.Generator().manual_seed(seed+90187)
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0003)
    sch=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=.001,total_steps=paired.STEPS,pct_start=.15)
    order=hashlib.sha256()
    for step in range(1,paired.STEPS+1):
        ix=torch.randint(len(y),(112,),generator=g)
        order.update(ix.numpy().tobytes())
        batch=xx[ix]
        if step%2:
            noise=torch.randint(-8,9,batch[:,2].shape,generator=g)
            order.update(noise.numpy().tobytes())
            batch[:,2]=torch.where(batch[:,1]!=0,(batch[:,2]+noise).clamp(1,1500),0)
        logits=model(batch)
        loss=F.cross_entropy(logits,yy[ix],label_smoothing=.015)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),3.,error_if_nonfinite=True)
        opt.step();sch.step()
    torch.save(model.state_dict(),folder/'paper.pt')
    cnn_seconds=time.monotonic()-begin
    features,names=statistics(x)
    params=dict(objective='multiclass',num_class=20,learning_rate=.05,num_leaves=31,min_data_in_leaf=20,
                lambda_l2=1.,num_threads=1,seed=seed,deterministic=True,force_col_wise=True,verbosity=-1)
    tree=lgb.train(params,lgb.Dataset(features,label=y),num_boost_round=102)
    tree.save_model(str(folder/'stats.txt'))
    ds.dump(rec,dict(design=ds.sha(HERE/'design.json'),ids=paired.m.rowhash(ids),batch_draw=order.hexdigest(),
                     neural_seconds=cnn_seconds,tree_seconds=time.monotonic()-begin-cnn_seconds,
                     neural_parameters=sum(p.numel() for p in model.parameters()),tree_count=tree.num_trees(),
                     feature_names=names,checkpoints={f:ds.sha(folder/f) for f in ('paper.pt','stats.txt')}))
    print('fit both',seed,round(time.monotonic()-begin,1),flush=True)

def score(pop):
    from assess_students import s_data
    if pop=='S_May':
        x,y,day,ids,w=s_data(pop)
        labels=ds.TASKS['mixed20']['classes']
        data=dict(x=x,y=y,weight=w,id=ids,cluster=day,classes=labels)
        stamp=ds.sha(HERE/'fits.json')
        folder=HERE/'may_predictions'
    else:
        stamp=ds.binding();data=ds.load(pop,'mixed20');x=data['x']
        folder=ds.HERE/'holdout/mixed20'/pop
    fits=ds.read(HERE/'fits.json')
    rows=[]
    for seed in SEEDS:
        home=HERE/f's{seed}';receipt=ds.read(home/'training.json')
        assert ds.sha(home/'training.json')==fits[str(seed)]
        dest=folder/f'baseline16k_s{seed}.npz'
        if not dest.exists():
            cnn=PaperCNN(20,0)
            assert ds.sha(home/'paper.pt')==receipt['checkpoints']['paper.pt']
            cnn.load_state_dict(torch.load(home/'paper.pt',map_location='cpu',weights_only=True))
            cnn.eval()
            assert ds.sha(home/'stats.txt')==receipt['checkpoints']['stats.txt']
            tree=lgb.Booster(model_file=home/'stats.txt')
            p=[];t=[]
            with torch.inference_mode():
                for i in range(0,len(x),256):
                    xx=x[i:i+256].astype('f4')
                    p.append(cnn(torch.from_numpy(xx)).argmax(1).numpy())
                    t.append(tree.predict(statistics(xx)[0],num_threads=1).argmax(1))
            ds.save(dest,data,{'paper_cnn':np.concatenate(p),'m0_stats':np.concatenate(t)},stamp)
        with np.load(dest) as z:
            assert str(z['freeze'])==stamp and np.array_equal(z['id'],data['id'])
            for name in ('paper_cnn','m0_stats'):
                v,_=ds.summary(data,z[name],np.ones(len(x),bool))
                rows.append(dict(seed=seed,model=name,**v))
    ds.csvout(HERE/f'{pop}.csv',rows)
    print('scored',pop,len(rows),flush=True)
if __name__=='__main__':
    paired.m.setup()
    if sys.argv[1]=='fit':
        freeze()
        for seed in SEEDS:train(seed)
        ds.dump(HERE/'fits.json',{str(s):ds.sha(HERE/f's{s}/training.json') for s in SEEDS})
    else:score(sys.argv[1])
