"""Frozen unadjusted comparisons and secondary use of the previously selected common decision rule."""
import csv,sys,time
from pathlib import Path
import joblib
import support as st
from support import HERE,D,BASE,np,rc,torch
sys.path.insert(0,str(D/'review'))
import populations as ds
sys.path.insert(0,str(D/'errors'))
from models import make_general,general

def fit_decision():
    inherited=ds.read(D/'pair_policy/selected.json')
    conf=inherited['selected']['natural']
    assert conf=='macro/0.03' and inherited['selected']['protected']=='raw'
    refs=ds.read(HERE/'lock.json')
    ids=[];x=[];y=[];months=[]
    for tag in ('202407','202411','202503'):
        with np.load(BASE/f'val_{tag}.npz') as z:
            ids.append(z['id']);x.append(z['X']);y.append(z['y']);months.append(np.full(len(ids[-1]),int(tag)))
    with np.load(D/'errors/signals/dev_splits.npz') as z:
        np.testing.assert_array_equal(z['id'],np.concatenate(ids));sel=z['fit']
    assert sel.sum()==52061
    xx=np.concatenate(x)[sel];yy=np.concatenate(y)[sel];mm=np.concatenate(months)[sel]
    fs={}
    for seed in (301,302):
        for arm in ('base','expanded_KD'):
            f=HERE/f'cal_{seed}_{arm}.joblib'
            q=rc.infer(st.load(seed,arm),xx)
            bundle=make_general(q,yy,mm)
            joblib.dump(bundle,f,compress=3);fs[f.name]=ds.sha(f)
    ds.dump(HERE/'decision.json',dict(config=conf,fit_rows=int(sel.sum()),files=fs,lock=ds.sha(HERE/'lock.json'),
                                      inherited=ds.sha(D/'pair_policy/selected.json'),split=ds.sha(D/'errors/signals/dev_splits.npz'),
                                      script=ds.sha(Path(__file__))))

def predict(seed,x):
    rec=ds.read(HERE/'decision.json');assert rec['lock']==ds.sha(HERE/'lock.json')
    pred={}
    for arm in (*st.ARMS,'base'):
        q=rc.infer(st.load(seed,arm),x)
        pred[arm]=q.argmax(1)
        if arm in ('base','expanded_KD'):
            file=HERE/f'cal_{seed}_{arm}.joblib';assert ds.sha(file)==rec['files'][file.name]
            pred[arm+'__natural']=general(q,joblib.load(file),rec['config']).argmax(1)
    return pred

def retrospective(tag):
    from fixed_assessment import cohort_data
    x,y,ids,days,prior=cohort_data(tag)
    w=(prior/np.bincount(y,minlength=20))[y]
    d=dict(y=y,weight=w,cluster=days,classes=ds.TASKS['mixed20']['classes'])
    s=[];svc=[]
    for seed in (301,302):
        p=HERE/f'{tag}_s{seed}.npz'
        if not p.exists():
            vals=predict(seed,x)
            with p.with_suffix('.tmp').open('wb') as f:np.savez_compressed(f,id=ids,lock=ds.sha(HERE/'decision.json'),**vals)
            p.with_suffix('.tmp').replace(p)
        with np.load(p) as z:
            np.testing.assert_array_equal(ids,z['id']);assert str(z['lock'])==ds.sha(HERE/'decision.json')
            for k in z.files:
                if k in ('id','lock'):continue
                a,b=ds.summary(d,z[k],np.ones(len(y),bool));key=dict(tag=tag,seed=seed,arm=k)
                s.append(dict(**key,**a));svc.extend(dict(**key,**i) for i in b)
    ds.csvout(HERE/(tag+'_scores.csv'),s);ds.csvout(HERE/(tag+'_services.csv'),svc)
if __name__=='__main__':
    from study_queue import wait_for
    st.setup();wait_for(HERE/'lock.json')
    if not (HERE/'decision.json').exists():fit_decision()
    for tag in ('S_May','202504_reference','202505_reference'):retrospective(tag)
