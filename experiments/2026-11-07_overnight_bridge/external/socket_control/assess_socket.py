from pathlib import Path
import json,sys
import numpy as np
HERE=Path(__file__).resolve().parent;D=HERE.parents[1]
sys.path.insert(0,str(D/'review'))
import populations as ds
from study_queue import wait_for,FINAL
def run():
    wait_for(FINAL);bound=ds.binding()
    meta=ds.read(HERE/'sample.json');assert meta['sample']==ds.sha(HERE/'sample.npz')
    with np.load(HERE/'sample.npz') as z:data={k:z[k] for k in z.files}
    if not len(data['X']):ds.dump(HERE/'complete.json',dict(eligible=0,freeze=bound));return
    sys.path.insert(0,str(D/'all53'))
    from confirm_readout import p
    from readout import StudentFamily
    p.core.setup(1)
    out=[];summaries=[];individual=[];n=len(data['X']);truth=data['y'];hi=ds.TAX.index('google-hangouts')
    rows={}
    for host,block in set(zip(data['host'],data['block'])):
        idx=np.flatnonzero((data['host']==host)&(data['block']==block)&data['complete'])
        if len(idx):rows[host,block]={str(data['arm'][i]):i for i in idx}
    assert len(rows)==meta['complete_triplets']
    synth=data['X'].copy()
    for a in rows.values():
        l,b=a['A1'],a['B'];synth[l,2,0]=data['X'][b,2,0];synth[b,2,0]=data['X'][l,2,0]
    both={'X':np.concatenate([data['X'],synth]).astype('f4')}
    for seed in (501,502):
        pp={};pp['teacher_march'],pp['teacher_fusion']=p.fusion.make_pair_predictor(seed)(both)
        model=StudentFamily('student447',seed);pp['student447_archived']=model.predict(both['X'],['archived'])['archived'];model.close()
        for name,q in pp.items():
            assert q.shape==(2*n,53) and np.isfinite(q).all()
            hard=q.argmax(1);y=hard[:n];fake=hard[n:];key=dict(model=name,seed=seed)
            for i,yp in enumerate(y):
                individual.append(dict(**key,trial=data['id'][i],complete=bool(data['complete'][i]),truth=ds.TAX[truth[i]],pred=ds.TAX[yp],H_probability=float(q[i,hi])))
            for host in ('all',*sorted(set(data['host']))):
                which={h:a for h,a in rows.items() if host=='all' or h[0]==host}
                for arm in ('A1','A2','B'):
                    idx=np.array([a[arm] for a in which.values()],dtype='i8')
                    # primary complete-triplet counts
                    summaries.append(dict(**key,host=host,arm=arm,n=len(idx),correct=int((y[idx]==truth[idx]).sum()),
                        H_true=int((truth[idx]==hi).sum()),H_tp=int(((truth[idx]==hi)&(y[idx]==hi)).sum()),
                        H_fp=int(((truth[idx]!=hi)&(y[idx]==hi)).sum())))
                for a,b,typ in [('A1','A2','real_repeat'),('A1','B','real_client_setting'),('A1','A1','change_only_first_1200_to_1357'),('B','B','change_only_first_1357_to_1200')]:
                    ix=np.array([v[a] for v in which.values()],dtype='i8');jx=np.array([v[b] for v in which.values()],dtype='i8')
                    after=y[jx] if a!=b else fake[jx];before=y[ix]
                    qb=q[jx,hi] if a!=b else q[jx+n,hi]
                    out.append(dict(**key,host=host,comparison=typ,pairs=len(ix),class_flips=int((before!=after).sum()),
                            H_flips=int(((before==hi)!=(after==hi)).sum()),correct_before=int((before==truth[ix]).sum()),
                            correct_after=int((after==truth[ix]).sum()),mean_H_probability_change_pp=(100*(qb-q[ix,hi]).mean() if len(ix) else '')))
    ds.csvout(HERE/'paired.csv',out);ds.csvout(HERE/'counts.csv',summaries);ds.csvout(HERE/'predictions.csv',individual)
    ds.dump(HERE/'complete.json',dict(freeze=bound,eligible=n,triplets=len(rows),rows=len(out)))
if __name__=='__main__':run()
