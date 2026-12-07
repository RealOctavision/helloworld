"""Score original gold training flows for targets with <200 rows in the two pools."""
import json
import sys
from pathlib import Path
import numpy as np
from scipy.special import expit

root=Path(__file__).resolve().parent
exp=root.parent
sys.path[:0]=[str(exp/'2026-11-19_app_classifier'),str(exp/'2026-11-15_student_distill53')]
from models import Predictor, setup, teacher_scores
sys.path.insert(0,str(exp/'2026-11-21_macro95'))
from train import Inputs, CACHE, corrections, read
from reference import mem_delta

def main():
    setup(3)
    teacher=Predictor('whole_flow_with_ipt',version='new')
    p=json.loads((root/'protocol.json').read_text())
    n=sum(np.bincount(read(CACHE/t,'y'),minlength=53) for t in ['train','trainplus'])
    rare=sorted(c for c in set(sum(p['cohorts'].values(),[])) if n[c]<200)
    edges=set(tuple(e) for v in p['edges'].values() for e in v if set(e)&set(rare))
    labels=sorted(set(i for e in edges for i in e))
    src=CACHE/'old_archive'; dst=root/'cache'/'archive'
    dst.mkdir(exist_ok=True,parents=True)
    ix=np.flatnonzero(np.isin(read(src,'y'),labels))
    x,s,y=[read(src,k)[ix] for k in ('X','s','y')]
    z=np.empty((len(ix),53),'f4')
    for lo in range(0,len(y),384):
        sl=slice(lo,lo+384)
        z[sl]=teacher_scores(teacher,x[sl],s[sl])
    ds=Inputs(x,s,z)
    lock=json.loads((exp/'2026-11-21_macro95/selected.json').read_text())
    choice=lock['choice']; ref=lock['base']
    odds=ds.odds+choice['class_weight']*corrections(ds)+choice['reference_weight']*mem_delta(ds)
    freq=(np.array(ref['predicted'])+ref['support'])/sum(ref['support'])
    u=(expit(odds)-np.array(ref['f1'])[ds.top]/2)/freq[ds.top]**choice['utility']
    order=np.argsort(-u,axis=1,kind='stable')
    for k,v in dict(ix=ix,y=y,z=z,top=np.take_along_axis(ds.top,order,axis=1),odds=np.take_along_axis(odds,order,axis=1)).items():
        np.save(dst/(k+'.npy'),v)
    meta=dict(rare=rare,labels=labels,rows=len(ix),support=[int(n[c]) for c in rare])
    (dst/'source.json').write_text(json.dumps(meta,indent=2))
    print(meta,flush=True)

if __name__=='__main__':
    main()
