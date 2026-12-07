"""Score frozen W44-trained model families once on the pre-existing W47 audit and expose daily variability."""
import sys,csv
from datetime import datetime,timezone
from pathlib import Path
K=Path(__file__).resolve().parent;sys.path.insert(0,str(K.parent))
from vintage_utils import *

ARMS=['raw_teacher','marginal_teacher','residual_teacher','raw_student','marginal_student','residual_student','head_ce','block_ce','block_kd']
DIFF=[('head_ce','raw_student'),('block_ce','head_ce'),('block_kd','block_ce'),('block_ce','residual_student'),('block_kd','residual_student'),
      ('residual_student','raw_student'),('residual_teacher','raw_teacher')]
DIFF += [(a,b) for a in ['raw_teacher','residual_teacher'] for b in ['raw_student','residual_student','head_ce','block_ce','block_kd']]
MET=['uniform','ordinary','accuracy']
def rates(c):
    c=c.astype('f8');t=c.sum(-1);h=c.sum(-2);hit=np.diagonal(c,axis1=-2,axis2=-1);obs=t>0
    ratios=c/np.maximum(t[...,None],1)
    d=np.diagonal(ratios,axis1=-2,axis2=-1);u=d*2/np.maximum(1e-14,obs+ratios.sum(-2))
    f=2*hit/np.maximum(1.,t+h)
    return np.stack(((u*obs).sum(-1)/obs.sum(-1),(f*obs).sum(-1)/obs.sum(-1),hit.sum(-1)/t.sum(-1)),axis=-1)
def main():
    assert sha(K/'DAY_INTERVAL.md')==(K/'interval.sha256').read_text().split()[0]
    ss=load(K/'target_selection.json');zref=load(K/'controls_lock.json')
    mid=C/'middle_followup';m=load(mid/'w47_predictions_lock.json');weights=load(mid/'models_lock.json')
    assert m['state_lock']==sha(mid/'models_lock.json') and m['input_sha']==zref['target']==ss['x_id_rank_row_sha']
    assert sha(mid/'w47_predictions.npz')==m['file_sha'] and sha(K/'controls.npz')==zref['predictions']
    assert m['selection']==sha(K/'target_selection.json') and ss['registered_sources'][str((K/'PROTOCOL.md').relative_to(ROOT))]==sha(K/'PROTOCOL.md')
    for rec in weights['trained']:assert sha(mid/f"{rec['arm']}_s{rec['seed']}.pt")==rec['sha']
    bundle={'selected':sha(K/'target_selection.json'),'mid_frozen':sha(mid/'models_lock.json'),'mid_prediction_lock':sha(mid/'w47_predictions_lock.json'),
            'independent_frozen':sha(K/'controls_lock.json'),'protocol':sha(K/'PROTOCOL.md'),'day_plan':sha(K/'DAY_INTERVAL.md'),'scorer':sha(Path(__file__))}
    stamp=K/'score_open.json'
    if stamp.exists():
        assert load(stamp)['inputs']==bundle
        if (K/'scored.json').exists():
            print('Existing interpretation and coefficients frozen');return
    else:dump(stamp,dict(utc=datetime.now(timezone.utc).isoformat(),inputs=bundle))
    with np.load(K/'target_rows.npz') as a,np.load(W/'design.npz') as z:
        ids=a['id'];ix=a['row'];np.testing.assert_equal(ids,z['id'][ix])
        y=z['y20'][ix].astype('i8');days=z['day'][ix];strata=z['known'][ix]
    md,dd=np.unique(days,return_inverse=True);assert len(md)==7
    truth_support=np.bincount(y,minlength=20);cl=names('mixed20');N=len(y);assert min(truth_support)>0
    with np.load(K/'controls.npz') as control,np.load(mid/'w47_predictions.npz') as fine:
        np.testing.assert_array_equal(ids,control['id']);np.testing.assert_array_equal(ids,fine['id'])
        vals={}
        for name in fine.files:
            if name in control:np.testing.assert_array_equal(fine[name],control[name])
        for sd in (301,302):
            for arm in ARMS:
                k=f'{arm}_s{sd}';p=(control[k] if k in control else fine[k]).astype('i8')
                assert len(p)==N and p.min()>=0 and p.max()<20
                vals[(sd,arm)]=p
    sums=[];svc=[];splits=[];diffs=[];cache={};full={};cms={}
    rng=np.random.default_rng(20221147);mult=rng.multinomial(7,[1/7]*7,size=4000)
    for (sd,a),p in vals.items():
        dcm=np.bincount((dd*20+y)*20+p,minlength=7*400).reshape(7,20,20)
        whole=dcm.sum(0);assert whole.sum()==N
        cms[f'{a}_{sd}']=dcm
        ev=rates(whole);full[sd,a]=ev
        sums.append(dict(seed=sd,arm=a,rows=N,services=int((truth_support>0).sum()),**dict(zip(MET,ev))))
        bs=rates(np.tensordot(mult,dcm,axes=(1,0)))
        leave=rates(whole[None]-dcm);byday=rates(dcm)
        cache[sd,a]=(bs,leave,byday)
        for i,day in enumerate(md):
            splits.append(dict(seed=sd,arm=a,subset='single_day',day=int(day),n=int(dcm[i].sum()),observed=int((dcm[i].sum(1)>0).sum()),**dict(zip(MET,byday[i]))))
            splits.append(dict(seed=sd,arm=a,subset='leave_out',day=int(day),n=int(N-dcm[i].sum()),observed=int(((whole-dcm[i]).sum(1)>0).sum()),**dict(zip(MET,leave[i]))))
        for g,mask in [('prior_known20',strata),('prior_outside',~strata)]:
            cm=np.bincount(y[mask]*20+p[mask],minlength=400).reshape(20,20)
            splits.append(dict(seed=sd,arm=a,subset=g,day='',n=int(mask.sum()),observed=int((cm.sum(1)>0).sum()),**dict(zip(MET,rates(cm)))))
        t=whole.sum(1);alerts=whole.sum(0);tp=whole.diagonal();um=whole/t[:,None];d=um.diagonal();uf=2*d/(1.+um.sum(0))
        for j,n in enumerate(cl):
            svc.append(dict(seed=sd,arm=a,service=n,truth=int(t[j]),alerts=int(alerts[j]),tp=int(tp[j]),fp=int(alerts[j]-tp[j]),
                fn=int(t[j]-tp[j]),precision=float(tp[j]/alerts[j]) if alerts[j] else '',recall=float(tp[j]/t[j]),f1=float(2*tp[j]/(t[j]+alerts[j])),uf1=float(uf[j])))
    for sd in (301,302):
        for a,b in DIFF:
            obs=(full[sd,a]-full[sd,b])*100;bs,leave,day=[(x-z)*100 for x,z in zip(cache[sd,a],cache[sd,b])]
            for j,n in enumerate(MET):
                lo,hi=np.quantile(bs[:,j],[.025,.975])
                diffs.append(dict(seed=sd,a=a,b=b,metric=n,delta_pp=float(obs[j]),daily_min=float(day[:,j].min()),daily_max=float(day[:,j].max()),
                    positive_days=int((day[:,j]>0).sum()),lodo_min=float(leave[:,j].min()),lodo_max=float(leave[:,j].max()),paired_date_q025=float(lo),paired_date_q975=float(hi)))
    for n,r in [('all',sums),('services',svc),('dates',splits),('differences',diffs)]:table(K/(n+'.csv'),r)
    save(K/'daily_confusions.npz',dates=md,**cms)
    fs=['all.csv','services.csv','dates.csv','differences.csv','daily_confusions.npz','score_open.json']
    dump(K/'scored.json',dict(utc=datetime.now(timezone.utc).isoformat(),frozen=bundle,outputs={f:sha(K/f) for f in fs},
        n=N,observed=len(cl),support=truth_support.tolist(),dates=md.tolist(),daily_n=np.bincount(dd).tolist(),
        old_strata={'known20':int(strata.sum()),'outside':int((~strata).sum())},cross_checked_raw_and_residual=8))
    print('Historical W47 one-time comparison',N,len(sums),len(diffs),flush=True)
if __name__=='__main__':main()
