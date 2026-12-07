from pathlib import Path
import sys
import numpy as np
HERE=Path(__file__).resolve().parent
P=HERE.parent;sys.path.insert(0,str(P))
import importlib.util
sp=importlib.util.spec_from_file_location('support_assessment_source',P/'assess.py')
a=importlib.util.module_from_spec(sp);sp.loader.exec_module(a)
st,ds,rc,D=a.st,a.ds,a.rc,a.D
ARMS=('original_CE','original_KD','expanded_CE')
def fit():
    assert not (HERE/'lock.json').exists()
    orig=ds.read(P/'decision.json');assert orig['config']=='macro/0.03' and ds.sha(P/'assess.py')==orig['script']
    ids=[];xx=[];yy=[];mo=[]
    for m in (202407,202411,202503):
        with np.load(st.BASE/f'val_{m}.npz') as z:
            ids.append(z['id']);xx.append(z['X']);yy.append(z['y']);mo.append(np.full(len(ids[-1]),m))
    with np.load(D/'errors/signals/dev_splits.npz') as z:
        np.testing.assert_array_equal(z['id'],np.concatenate(ids));sel=z['fit']
    assert int(sel.sum())==orig['fit_rows']
    x,y,month=[np.concatenate(v)[sel] for v in (xx,yy,mo)]
    files={}
    for s in (301,302):
        for arm in ARMS:
            q=rc.infer(st.load(s,arm),x);p=HERE/f'{arm}_{s}.joblib'
            a.joblib.dump(a.make_general(q,y,month),p,compress=3);files[p.name]=ds.sha(p)
    ds.dump(HERE/'lock.json',dict(files=files,source=ds.sha(P/'decision.json'),code=ds.sha(Path(__file__)),design=ds.sha(HERE/'PLAN.md'),fit_n=int(sel.sum())))
def predict(seed,x,all_arms=True):
    lk=ds.read(HERE/'lock.json');orig=ds.read(P/'decision.json');assert lk['source']==ds.sha(P/'decision.json') and lk['code']==ds.sha(Path(__file__))
    pred={}
    for arm in ((*st.ARMS,'base') if all_arms else ARMS):
        if arm in ARMS:f=HERE/f'{arm}_{seed}.joblib';assert ds.sha(f)==lk['files'][f.name]
        else:f=P/f'cal_{seed}_{arm}.joblib';assert ds.sha(f)==orig['files'][f.name]
        q=rc.infer(st.load(seed,arm),x)
        pred[arm]=q.argmax(1)
        pred[arm+'__natural']=a.general(q,a.joblib.load(f),orig['config']).argmax(1)
    return pred
def retrospect(tag):
    from fixed_assessment import cohort_data
    x,y,ids,day,prior=cohort_data(tag);w=(prior/np.bincount(y,minlength=20))[y]
    d=dict(y=y,weight=w,cluster=day,classes=ds.TASKS['mixed20']['classes'])
    rr=[]
    for s in (301,302):
        f=HERE/f'{tag}_s{s}.npz'
        if not f.exists():
            preds=predict(s,x,False)
            with np.load(P/f'{tag}_s{s}.npz') as z:
                np.testing.assert_array_equal(z['id'],ids)
                for arm in ARMS:np.testing.assert_array_equal(z[arm],preds[arm])
            with f.with_suffix('.tmp').open('wb') as fp:np.savez_compressed(fp,id=ids,lock=ds.sha(HERE/'lock.json'),**preds)
            f.with_suffix('.tmp').replace(f)
        with np.load(f) as z:
            for arm in ARMS:
                v,_=ds.summary(d,z[arm+'__natural'],np.ones(len(y),bool))
                rr.append(dict(tag=tag,seed=s,arm=arm,**v))
    ds.csvout(HERE/f'{tag}_scores.csv',rr)
if __name__=='__main__':
    st.setup()
    if not (HERE/'lock.json').exists():fit()
    for tag in ('S_May','202504_reference','202505_reference'):retrospect(tag)
