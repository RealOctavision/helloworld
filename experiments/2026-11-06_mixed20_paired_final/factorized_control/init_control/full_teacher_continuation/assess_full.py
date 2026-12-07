"""Rebase compact KPI on the full continued teacher, and isolate KD under the 50-epoch recipe."""
import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
INIT=HERE.parent
CE=INIT/'long_ce'
sys.path.insert(0,str(INIT))
from assess_init import POPS,population,checked_prediction,frozen,read
from readout import SEEDS,arr_sha,file_sha,write_json
from summarize import scores,NAMES,aggregate,write_csv
from factor_model import load_compact
from train_full import load_full

MODELS={"M2_KD_50":(HERE,load_full),"I_CE_50":(CE,load_compact)}
ARMS=("M2","M2_KD_50","I_KD_50","I_CE_50")
PAIRS=(("M2_KD_50","M2"),("M2_KD_50","I_KD_50"),("M2","I_KD_50"),("I_KD_50","I_CE_50"),
       ("M2","I_CE_50"),("M2_KD_50","I_CE_50"))


def full_locks():
    out={}
    for arm,(folder,load) in MODELS.items():
        p=folder/'training_lock.json'
        if not p.exists():raise RuntimeError(f'Requires all five {arm} fits and sealed lock')
        record=read(p)
        assert record["design_sha256"]==file_sha(folder/'design_lock.json')
        assert set(record['outputs'])==set(map(str,SEEDS))
        for s in SEEDS:
            row=record['outputs'][str(s)]
            ckpt=folder/'runs'/f's{s}'/(arm+'.pt')
            assert file_sha(ckpt)==row['sha256']
            state=torch.load(ckpt,weights_only=True,map_location='cpu')
            assert (state['seed'],state['arm'],state['epoch'])==(s,arm,row['epoch'])
            model=load(ckpt); params=sum(p.numel() for p in model.parameters())
            assert params==695593 if arm=='M2_KD_50' else params<=139118
            out[arm,s]=dict(sha256=row['sha256'],epoch=row['epoch'],params=params,
                lock_sha=file_sha(p),path=str(ckpt.relative_to(folder)))
    return out


def prediction_path(arm,s,tag):
    root=MODELS[arm][0]/'predictions'
    return root/f"{arm}_s{s}_{tag}.npy",root/f"{arm}_s{s}_{tag}.json"


def read_new(arm,s,tag,z,locks):
    path,mp=prediction_path(arm,s,tag);m=read(mp)
    assert m['pred_sha256']==file_sha(path) and m['sha256']==locks[arm,s]['sha256'] and m['lock_sha']==locks[arm,s]['lock_sha']
    assert m['ordered_ids_sha256']==z['id_sha'] and m['ordered_y_sha256']==z['y_sha'] and m['archive_sha256']==z['archive']
    pred=np.load(path,allow_pickle=False)
    assert pred.shape==z['y'].shape and pred.min()>=0 and pred.max()<20
    return pred


@torch.inference_mode()
def infer(shard):
    locks=full_locks()
    for tag in POPS:
        z=population(tag,True)
        for s in SEEDS:
            for i,(arm,(folder,load)) in enumerate(MODELS.items()):
                if shard is not None and (s-SEEDS[0]+i)%2!=shard:continue
                path,mp=prediction_path(arm,s,tag);path.parent.mkdir(exist_ok=True)
                if mp.exists():
                    read_new(arm,s,tag,z,locks);continue
                rec=locks[arm,s];model=load(folder/rec['path']);tic=time.monotonic()
                x=z["X"];pred=np.empty(len(x),dtype=np.uint8)
                for j in range(0,len(x),96):
                    inp=torch.from_numpy(x[j:j+96]).float();out=model(inp)
                    assert out.shape==(len(inp),20) and out.isfinite().all()
                    pred[j:j+len(inp)]=out.argmax(1).numpy()
                with path.with_suffix('.tmp').open('wb') as f:np.save(f,pred,allow_pickle=False)
                path.with_suffix('.tmp').replace(path)
                write_json(mp,dict(**rec,arm=arm,seed=s,month=tag,pred_sha256=file_sha(path),
                    ordered_ids_sha256=z['id_sha'],ordered_y_sha256=z['y_sha'],archive_sha256=z['archive'],
                    n=len(pred),batch=96,seconds=time.monotonic()-tic))
                print('scored',tag,arm,s,round(time.monotonic()-tic,1),flush=True)


def summarize():
    from sklearn.metrics import f1_score,accuracy_score
    new,old,old_sha=frozen();locks=full_locks()
    rows=[]; contrasts=[]; pairseed=[];kpis=[];maxerr=0
    for tag in POPS:
        z=population(tag,False)
        allpred={(a,s):(read_new(a,s,tag,z,locks) if a in MODELS else checked_prediction(a,s,tag,z,new,old,old_sha)) for s in SEEDS for a in ARMS}
        weight=z.get('weight',np.ones(len(z['id']),float)).astype('f8')
        subsets=[('S_May' if tag=='S_May' else 'school_full',np.ones(len(weight),bool))]
        if tag!='S_May':subsets.append(('historical_common',z['common']))
        for split,mask in subsets:
            y=z['y'][mask].astype('i4'); w=weight[mask]; _,ds=np.unique(z['day'][mask],return_inverse=True)
            month='202505' if tag=='S_May' else tag;nd=int(ds.max())+1
            rand=np.random.default_rng(20261106+int(month))
            datew=rand.multinomial(nd,np.ones(nd)/nd,2000).astype(float);seedw=rand.multinomial(5,np.ones(5)/5,2000).T[:,:,None]/5
            pts={};boots={}
            for s in SEEDS:
                for a in ARMS:
                    p=allpred[a,s][mask]; cmday=np.bincount(ds*400+y*20+p,weights=w,minlength=nd*400).reshape(nd,400)
                    cm=cmday.sum(0).reshape(20,20);pt=100*scores(cm);pts[a,s]=pt
                    uniform=w/cm.sum(1)[y]
                    verify=100*np.array([f1_score(y,p,average='macro',sample_weight=w),f1_score(y,p,average='macro',sample_weight=uniform),accuracy_score(y,p,sample_weight=w)])
                    maxerr=max(maxerr,float(np.abs(verify-pt).max()))
                    boots[a,s]=100*scores((datew@cmday).reshape(-1,20,20))
                    rows.append(dict(split=split,month=month,arm=a,seed=s,n=len(y),days=nd,**{n+'_pct':v for n,v in zip(NAMES,pt)}))
                for a in ("I_CE_50","I_KD_50"):
                    params=locks[a,s]['params'] if a in MODELS else new[a,s]['parameters']
                    for teacher in ('M2','M2_KD_50'):
                        delta=pts[teacher,s][0]-pts[a,s][0];size=695593/params
                        kpis.append(dict(split=split,month=month,teacher=teacher,student=a,seed=s,gap_pp=delta,ratio=size,joint_pass=delta<=2 and size>=5))
            for a,b in PAIRS:
                d=np.stack([pts[a,s]-pts[b,s] for s in SEEDS]);cross=(np.stack([boots[a,s]-boots[b,s] for s in SEEDS])*seedw).sum(0)
                lo,hi=np.quantile(cross,[.025,.975],axis=0)
                for i,n in enumerate(NAMES):
                    contrasts.append(dict(split=split,month=month,term=f"{a} minus {b}",metric=n,mean_pp=d[:,i].mean(),
                        positive_seeds=int((d[:,i]>0).sum()),min_pp=d[:,i].min(),max_pp=d[:,i].max(),crossed_low=lo[i],crossed_high=hi[i]))
                    pairseed.extend(dict(split=split,month=month,term=f"{a} minus {b}",metric=n,seed=s,delta_pp=v) for s,v in zip(SEEDS,d[:,i]))
    assert len(rows)==100 and maxerr<1e-7
    for dir_ in (HERE,CE):
        files={'per_seed.csv':rows,'summary.csv':aggregate(rows),'contrasts.csv':contrasts,'paired_seeds.csv':pairseed,'kpi.csv':kpis}
        for name,rr in files.items():
            # Cross-conditions tables reference the one canonical full comparison report.
            if dir_==CE:
                rr=[r for r in rr if r.get('arm')=='I_CE_50' or 'I_CE_50' in r.get('term','') or r.get('student')=='I_CE_50']
            write_csv(dir_/name,rr)
        write_json(dir_/'evaluation_verified.json',dict(training_locks={a:locks[a,201]['lock_sha'] for a in MODELS},
            metric_cells_checked=len(rows)*3,sklearn_max_error_pct=maxerr,
            archived_new_predictions=sum(len(list((folder/'predictions').glob('*.npy'))) for folder,_ in MODELS.values()),
            output_sha256={k:file_sha(dir_/k) for k in files}))
    print('full control complete',len(rows),maxerr,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('job',choices=('infer','summarize'));parser.add_argument('--shard',type=int,choices=(0,1))
    args=parser.parse_args();torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.backends.nnpack.set_flags(False)
    if args.job=='infer':infer(args.shard)
    else:summarize()
