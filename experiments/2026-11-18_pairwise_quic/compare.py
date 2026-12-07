"""Compare on March XS only; freeze choices then score April/May and ORIG."""
import argparse,json,os,sys
from pathlib import Path
from tempfile import gettempdir
import numpy as np
from scipy.special import softmax
import torch
from torch import nn
from torch.nn import functional as F
from pair_repair import C,B,head_fit,tokens,neighborhood,PairRepair,fit_packet_update

D=Path(__file__).resolve().parent
CACHE=Path(os.environ.get('QUIC_PAIR_CACHE',str(Path(gettempdir())/'capstone_quic_pairs_v1')))
R=Path('experiments/2026-11-18_report_followup/remote/matched')
prior=np.bincount(np.load(R/'calibration/y.npy'),minlength=C)+1.
prior/=prior.sum()
torch.set_num_threads(2)


def load(m,split,seed):
    def read(s):
        with np.load(CACHE/f'{m}_{split}_{s}.npz') as d: return dict(d)
    d={**read('data'),**read(seed)}
    d['t']=tokens(d['x'])
    return d


def score(y,p,w):
    cm=np.bincount(y*C+p,weights=w,minlength=C*C).reshape(C,C)
    return summarize(cm)


def summarize(cm):
    f=200*cm.diagonal()/(cm.sum(0)+cm.sum(1)).clip(1)
    return dict(f1=float(f.mean()),accuracy=float(100*cm.trace()/cm.sum()),class_f1=f.tolist())


def predict(m,split,seed,chosen):
    s=load(m-1,'quota',seed);o=load(202412,'quota',seed);q=load(m,split,seed)
    base=q['z']; head=head_fit(s,prior)(q)
    packet=fit_packet_update(s,prior).predict(q["h"],q["z"],q["t"])
    models={'frozen':base,'head':head,'packet_global':packet}
    # Neighborhood prior correction uses only historical January frequencies.
    kn=neighborhood(s,q,prior)
    models['knn']=kn
    for a in [0.25,0.5,1.]:
        models['memory_'+str(a)]=head+a*kn
    # Local confusion matrix control: errors are routed to labels of similar recent examples.
    def local():
        out=[]
        for j in range(0,len(base),512):
            z=head[j:j+512];b=z.argmax(1);sim=q['h'][j:j+512]@s['h'].T/16
            candidate=(s['z'].argmax(1)[None,:]==b[:,None]); weights=np.exp(24*(sim-1))*candidate
            counts=np.bincount(s['y'],minlength=C)+.1
            vote=weights@(np.eye(C)[s['y']]*(prior/(counts/counts.sum()))[None,:])
            # One identity pseudo-observation regularizes the transition.
            vote[np.arange(len(b)),b]+=1
            out.append(.5*softmax(z,axis=1)+.5*vote/vote.sum(1,keepdims=True))
        return np.concatenate(out)
    models['local_confusion']=local()
    for mode,shift,edges in [('pair',True,True),('only_recent',False,True),('more_edges',True,False)]:
        obj=PairRepair(s,o,prior,use_shift=shift,use_edges=edges)
        for anchor,logits in [('head',head),('packet',packet)]:
            for a in [.25,.5,1.]:
                key=f'{mode}_{anchor}_{a}'
                if chosen is None or key in chosen:
                    models[key]=obj.predict(q['t'],logits,a)
    if chosen is not None:
        models={k:v for k,v in models.items() if k in chosen}
    return q,{k:v.argmax(1) for k,v in models.items()}


def write(name,obj):
    (D/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n')


def evaluate(stage):
    dev=stage=='dev'
    seeds=['results','results_s9512','results_s9513']
    lock=None if dev else json.loads((D/'locked.json').read_text())
    folds=[(202503,'test')] if dev else [(m,k) for m in [202504,202505] for k in ['test','fresh']]
    rows={};day_stats={}
    for m,co in folds:
        fold=f'{m}_{co}';rows[fold]={}
        for seed in seeds:
            q,ps=predict(m,co,seed,lock)
            rows[fold][seed]={k:score(q['y'],p,q['w']) for k,p in ps.items()}
            if not dev and co=='fresh':
                day=np.load(CACHE/f'{m}_fresh_days.npy')
                for k,p in ps.items():
                    cm=np.bincount(day*C*C+q['y']*C+p,weights=q['w'],minlength=(day.max()+1)*C*C).reshape(-1,C,C)
                    summ=np.stack([cm.diagonal(axis1=1,axis2=2),cm.sum(1)+cm.sum(2)],axis=-1)
                    day_stats.setdefault((m,k),[]).append(summ)
        av={k:round(np.mean([r[k]['f1'] for r in rows[fold].values()]),4) for k in next(iter(rows[fold].values()))}
        print(fold, sorted(av.items(),key=lambda kv:-kv[1]),flush=True)
        if dev:
            best=max((k for k in av if k.startswith('pair_')),key=av.get)
            _,anchor,a=best.split('_')
            memory=max((k for k in av if k.startswith('memory_')),key=av.get)
            write('locked.json',[best,f'only_recent_{anchor}_{a}',f'more_edges_{anchor}_{a}',memory,'head','packet_global','knn','local_confusion','frozen'])
    write(stage+'.json',rows)
    if day_stats:
        summaries={}
        for m in [202504,202505]:
            draws=np.random.default_rng(81662).multinomial(len(day_stats[m,lock[0]][0]), np.full(len(day_stats[m,lock[0]][0]),1/len(day_stats[m,lock[0]][0])),size=1500)
            def boots(k):
                d=np.array(day_stats[m,k]);a=draws@d[:,:,:,0];b=draws@d[:,:,:,1]
                return (200*a/np.maximum(1,b)).mean((0,2))
            summaries[m]={k:np.quantile(boots(lock[0])-boots(k),[.025,.975]).tolist() for k in lock}
        write('day_intervals.json',summaries)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['dev','confirm']);evaluate(ap.parse_args().stage)

