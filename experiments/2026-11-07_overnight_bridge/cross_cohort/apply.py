"""Transfer one frozen prior decision rule across three historical label taxonomies."""
import argparse,csv,json,sys
from pathlib import Path
import numpy as np
import torch
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
HIST=ROOT/'side_experiments/2026-11-05_temporal_robustness'
sys.path.insert(0,str(HIST))
import replay_core as rc
BASE=ROOT/'side_experiments/2026-11-06_specificity53/unused_may'
NAMES=rc.read(ROOT/'side_experiments/2026-11-05_all_services/inventory.json')['classes']
TASKS=('mixed20','google20','nongoogle13')
FAMILIES=('teacher','prefix3','cnn33')
def lock():
    files=[Path(__file__),HERE/'PLAN.md',HIST/'protocol.json',HIST/'replay_core.py',
           HERE.parent/'all53/decision/selection.json']
    files += [HIST/tag/(fam+'_selected.json') for tag in TASKS for fam in FAMILIES]
    rec=dict(files={str(f.relative_to(ROOT)):rc.sha(f) for f in files},tau=[0.,.1,.35])
    path=HERE/'weight_lock.json'
    if path.exists():assert rc.read(path)==rec
    else:rc.dump(path,rec)
    return rc.sha(path)
def go(tag,pop):
    frozen=lock();rc.setup();torch.set_num_threads(1)
    if pop=='April':
        assert (HERE.parent/'review/final_family_lock.json').exists()
        path=HERE.parent/'unseen_april/s_202504.npz'
        assert rc.sha(path)==rc.read(path.parent/'sample.json')['sample']
    else:
        path=BASE/'s_202505.npz'
        assert rc.sha(path)==rc.read(BASE/'sample.json')['cohort_sha256']
    prof=rc.read(HIST/'protocol.json')
    classes=prof['cohorts'][tag]['classes']
    index=np.array([NAMES.index(c) for c in classes])
    assert np.array_equal(index,prof['cohorts'][tag]['codes'])
    with np.load(path) as z:
        ix=np.isin(z['y'],index)
        x,src_y,ids,w,day=(z[k][ix] for k in ['X','y','id','weight','day'])
    rev=np.full(53,-1);rev[index]=np.arange(len(index));y=rev[src_y]
    logprior=np.asarray(rc.read(HERE.parent/'all53/decision/selection.json')['prior'])[index]
    rows=[];services=[]
    out=HERE/f'{tag}_{pop}';out.mkdir(exist_ok=True)
    for s in prof['seeds'][tag]:
        vals={}
        for fam in FAMILIES:
            obj=rc.Teacher(tag,s) if fam=='teacher' else rc.Student(tag,s,fam)
            q=obj.prob(x)
            assert q.shape==(len(y),len(classes)) and np.isfinite(q).all()
            base=q.argmax(1)
            for t in (0.,.1,.35):
                z=np.log(q.astype('f8').clip(1e-30))+t*logprior
                pred=z.argmax(1)
                if 'google-hangouts' in classes and t:
                    h=classes.index('google-hangouts');z[:,h]=-np.inf;pred=z.argmax(1);pred[base==h]=h
                if not t:assert np.array_equal(pred,base)
                vals[f'{fam}_{t}']=pred.astype('u1')
                c=len(classes)
                cm=np.bincount(c*y+pred,weights=w,minlength=c*c).reshape(c,c)
                b=cm/cm.sum(1,keepdims=True)
                f=lambda m:2*np.diag(m)/(m.sum(1)+m.sum(0))
                key=dict(tag=tag,pop=pop,seed=s,model=fam,t=t,n=len(ids),weighted_n=round(w.sum()))
                rows.append(dict(**key,natural=f(cm).mean(),uniform=f(b).mean(),accuracy=cm.trace()/cm.sum()))
                for j,name in enumerate(classes):
                    services.append(dict(**key,service=name,raw_true=int((y==j).sum()),raw_pred=int((pred==j).sum()),
                                         natural=f(cm)[j],uniform=f(b)[j],recall=b[j,j],
                                         precision=cm[j,j]/max(1e-20,cm[:,j].sum())))
            print(tag,pop,s,fam,flush=True)
        np.savez_compressed(out/f'{s}.npz',id=ids,weight=w,day=day,y=y,lock=frozen,**vals)
    for filename,data in [('scores.csv',rows),('services.csv',services)]:
        with (out/filename).open('w',newline='') as fp:
            writer=csv.DictWriter(fp,fieldnames=list(data[0]));writer.writeheader();writer.writerows(data)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('tag',choices=TASKS);ap.add_argument('pop',choices=('April','May'))
    args=ap.parse_args();go(args.tag,args.pop)
