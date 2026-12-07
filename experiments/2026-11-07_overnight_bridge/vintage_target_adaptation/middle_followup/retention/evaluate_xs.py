"""Score the fixed W44-adapted models on the two reused 2025 XS panels."""
import argparse
from pathlib import Path
import sys
from datetime import datetime,timezone

import numpy as np
import torch

OUT=Path(__file__).resolve().parent
MID=OUT.parent
sys.path.insert(0,str(MID))
from train_middle import VINT,D,ARMS,SEEDS,st,adapter,w44
from fixed_assessment import cohort_data,save_csv
sys.path.insert(0,str(D/'review'))
from contrasts import internal
import populations as ds
from vintage_utils import keys

PAIRS=[('head_ce','raw_student'),('block_ce','raw_student'),('block_ce','head_ce'),
       ('block_kd','block_ce'),('block_ce','residual_student'),('residual_student','raw_student'),
       ('residual_teacher','raw_teacher'),('raw_teacher','block_ce'),('residual_teacher','block_ce')]


def logits_residual(q,coef):
    l,f=adapter.design(q)
    return (l+f@coef).argmax(1).astype('u1')


def read(tag,sd):
    x,y,ids,day,prior=cohort_data(f'{tag}_reference')
    with np.load(D/f'errors/signals/{tag}.npz') as z:
        for key,val in [('id',ids),('y',y),('day',day)]:np.testing.assert_array_equal(z[key],val)
        w=z['weight']
    np.testing.assert_allclose(w,(prior/np.bincount(y,minlength=20))[y])
    with np.load(D/f'compact/audit/{tag}.npz') as z:
        np.testing.assert_array_equal(ids,z['id']);keep=z['keep_mixed']
    with np.load(D/f'teacher/overlap/{tag}_matches.npz') as z:keep &= ~z['extended']
    with np.load(D/f'pair_policy/probabilities/{tag}_champion_{sd}.npz') as z:
        assert str(z['model'])==st.rc.sha(D/'teacher/extended/champion_lock.json')
        np.testing.assert_array_equal(z['id'],ids);tq=z['q']
    return x,y,ids,day,w,keep,tq


def run(sd):
    lock=st.rc.read(MID/'models_lock.json')
    for p,h in lock['files'].items():assert st.rc.sha(D/p)==h
    net=st.load(sd,'expanded_KD')
    assert st.weights_hash(net)==lock['sources'][str(sd)]['base_state_hash']
    local={}
    import copy
    for name in ARMS:
        ck=MID/f'{name}_s{sd}.pt';re=next(r for r in lock['trained'] if r['seed']==sd and r['arm']==name)
        assert st.rc.sha(ck)==re['sha']
        local[name]=copy.deepcopy(net).eval()
        local[name].load_state_dict(torch.load(ck,weights_only=True,map_location='cpu'))
    purchase_x,_,_,_=w44();wk=np.unique(keys(purchase_x))
    with np.load(VINT/'fitted_rules.npz') as z:
        rules={role:z[f'residual_{model}_{sd}_1024'] for role,model in [('teacher','champion'),('student','expanded_KD')]}
    outputs=[];coverage={}
    for tag in ('202505','202504'):
        x,y,ids,day,w,keep,tq=read(tag,sd)
        w44seen=np.concatenate([np.isin(keys(x[i:i+8192]),wk) for i in range(0,len(x),8192)])
        coverage[tag]=dict(total=len(x),prior_2025_exposed=int((~keep).sum()),w44_purchase_ppi_matches=int(w44seen.sum()))
        keep &= ~w44seen
        pred={'raw_teacher':tq.argmax(1).astype('u1'),'residual_teacher':logits_residual(tq,rules['teacher'])}
        with np.load(D/f'pair_policy/predictions/{tag}_champion_{sd}.npz') as z:
            np.testing.assert_array_equal(z['id'],ids);np.testing.assert_array_equal(z['raw'],pred['raw_teacher'])
        for name,student in [('raw_student',net),*local.items()]:
            q=st.rc.infer(student,x)
            assert np.isfinite(q).all() and q.shape==(len(x),20)
            np.testing.assert_allclose(q.sum(1),1,atol=2e-5)
            pred[name]=q.argmax(1).astype('u1')
            if name=='raw_student':
                with np.load(D/f'student_support/{tag}_reference_s{sd}.npz') as z:
                    np.testing.assert_array_equal(z['id'],ids)
                    np.testing.assert_array_equal(z['expanded_KD'],pred[name])
                pred['residual_student']=logits_residual(q,rules['student'])
        predpath=OUT/f'{tag}_s{sd}.npz'
        with predpath.with_suffix('.tmp').open('wb') as f:np.savez_compressed(f,id=ids,**pred)
        predpath.with_suffix('.tmp').replace(predpath)
        rr=[];ss=[];dd=[]
        for subset,mask in [('all',np.ones(len(x),bool)),('exclude_seen',keep)]:
            dates,g=np.unique(day[mask],return_inverse=True);k=len(dates)
            weights=np.r_[np.ones((1,k)),np.random.default_rng(20261107).multinomial(k,np.full(k,1/k),1000)]
            values={}
            yy=y[mask].astype('i8');ww=w[mask]
            for name,pp in pred.items():
                cm=np.bincount(g*400+yy*20+pp[mask].astype('i8'),weights=ww,minlength=k*400).reshape(k,400)
                v=internal((weights@cm).reshape(-1,20,20),None);values[name]=v
                meta=dict(month=tag,seed=sd,subset=subset,arm=name,n=len(yy),weighted_n=ww.sum())
                rr.append(dict(**meta,**{met:100.*v[met][0] for met in ('natural','uniform','accuracy')}))
                c=cm.sum(0).reshape(20,20);r=c.sum(1);q=c.sum(0);u=c/r[:,None];d=c.diagonal()
                for j,cl in enumerate(ds.TASKS['mixed20']['classes']):
                    ss.append(dict(**meta,service=cl,truth=r[j],alerts=q[j],tp=d[j],
                        f1=100*(2*d[j]/(r[j]+q[j])),uniform_f1=100*2*u[j,j]/(1+u.sum(0)[j])))
            for left,right in PAIRS:
                for metric in ('natural','uniform','accuracy'):
                    diff=100*(values[left][metric]-values[right][metric])
                    lo,hi=np.quantile(diff[1:],[.025,.975])
                    dd.append(dict(month=tag,seed=sd,subset=subset,a=left,b=right,metric=metric,
                                   delta_pp=diff[0],day_lo=lo,day_hi=hi))
        for key,tab in [('scores',rr),('services',ss),('contrasts',dd)]:
            file=OUT/f'{tag}_s{sd}_{key}.csv';save_csv(file,tab);outputs.append(file)
        outputs.append(predpath)
        print('finished',tag,sd,len(x),coverage[tag],flush=True)
    st.rc.dump(OUT/f'receipt_{sd}.json',dict(complete_utc=datetime.now(timezone.utc).isoformat(),
        plan=st.rc.sha(OUT/'PLAN.md'),program=st.rc.sha(Path(__file__)),models=st.rc.sha(MID/'models_lock.json'),
        coverage=coverage,original_teacher_student_disagreements=0,outputs={f.name:st.rc.sha(f) for f in outputs}))


if __name__=='__main__':
    arg=argparse.ArgumentParser();arg.add_argument('seed',type=int,choices=SEEDS)
    st.setup()
    run(arg.parse_args().seed)
