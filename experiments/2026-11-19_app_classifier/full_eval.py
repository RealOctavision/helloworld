"""Evaluate the frozen two-classifier routing rule on every flow of the established test cohort."""
import json,os
import joblib
import numpy as np
import torch
from models import HERE,EXP,DATA,Predictor,setup,stats69,forward_neural
from branch import tail_features
from disagreement import geometry
from threadpoolctl import threadpool_limits
import xgboost as xgb

def route(z,v,n,tail,gate,threshold):
    # geometry expects the tail feature segment at offset 256. Supply just its requested columns.
    extra=np.zeros((len(z),280),'f4');extra[:,256:]=tail
    a,b,i,features=geometry((z,v,n,extra,None))
    if not len(i):return a
    adv=gate.predict(features);selected=i[adv>threshold];a[selected]=b[selected];return a

def summarize(y,day,p,base):
    y=y.astype('i8');days,di=np.unique(day,return_inverse=True);d=len(days)
    by=lambda a:np.bincount(di*53+a,minlength=d*53).reshape(d,53)
    truth=by(y)
    def counts(pred):
        right=(pred==y);tp=np.bincount(di[right]*53+y[right],minlength=d*53).reshape(d,53)
        return tp,truth+by(pred.astype('i8'))
    def metrics(t,den):return 2*t.sum(-1)/den.sum(-1), (2*t/np.maximum(1,den)).mean(-1)
    tp,den=counts(p);bt,bd=counts(base)
    a,f=metrics(tp.sum(0),den.sum(0));ba,bf=metrics(bt.sum(0),bd.sum(0))
    draws=np.random.default_rng(11395).multinomial(d,np.full(d,1/d),size=1500)
    sa,sf=metrics(draws@tp,draws@den);qa,qf=metrics(draws@bt,draws@bd)
    return dict(accuracy=float(a),macro_f1=float(f),acc_delta_pp=100*float(a-ba),f1_delta_pp=100*float(f-bf),
                acc_delta_day95_pp=(100*np.quantile(sa-qa,[.025,.975])).tolist(),f1_delta_day95_pp=(100*np.quantile(sf-qf,[.025,.975])).tolist(),
                corrected=int(np.sum((p==y)&(base!=y))),broken=int(np.sum((p!=y)&(base==y))),
                per_class_f1=(2*tp.sum(0)/np.maximum(1,den.sum(0))).tolist())
@torch.inference_mode()
def main():
    setup(3);out=HERE/'full';out.mkdir(exist_ok=True)
    t=Predictor('whole_flow_with_ipt',version='new');gate=joblib.load(HERE/'runs/disagreement_gate.joblib')
    opts=json.loads((HERE/'runs/disagreement_lock.json').read_text());frm=DATA/'test';x=np.load(frm/'X.npy',mmap_mode='r');s=np.load(frm/'s.npy',mmap_mode='r')
    v=np.load(DATA/'v2/test_logits.npy',mmap_mode='r');config=json.loads((DATA/'v2/frozen.json').read_text())
    vbias=np.array(config['best']['bias'],'f4');lp=np.log(np.load(HERE/'cache/adapt/eligible_prior.npy')+1);lp-=lp.mean()
    base=np.load(EXP/'2026-11-18_report_followup/remote/fresh_results/always.npy',mmap_mode='r')
    pub=np.load(DATA/'v2/test_predictions.npy',mmap_mode='r')
    arrays={f'{mode}_{m}':np.lib.format.open_memmap(out/f'{mode}_{m}.npy',mode='w+',shape=(len(x),),dtype='u1') for mode in opts for m in opts[mode]}
    mismatches=0
    for lo in range(0,len(x),2048):
        sl=slice(lo,lo+2048);xx=np.asarray(x[sl],'f4');ss=s[sl]
        nn=np.concatenate([forward_neural(t.cnn,torch.from_numpy(xx[i:i+512]),ss[i:i+512]).numpy() for i in range(0,len(xx),512)])
        tree=t.tree.inplace_predict(stats69(ss,'with_ipt'),predict_type='margin')
        length=(xx[:,1]!=0).sum(1);bias=t.bias[np.searchsorted(t.bounds,length)]
        z=((1-t.weight)*nn+t.weight*tree+bias).astype('f4');n=(nn+bias).astype('f4');vv=v[sl]+vbias[np.searchsorted(config['bounds'],length)]
        mismatches+=int((z.argmax(1)!=base[sl]).sum())
        assert np.array_equal(vv.argmax(1),pub[sl])
        tail=tail_features(xx,ss)
        for field,p in opts['disagreement_gate'].items():arrays['disagreement_gate_'+field][sl]=route(z,vv,n,tail,gate,p['mix'])
        for field,p in opts['interpolation'].items():arrays['interpolation_'+field][sl]=((1-p['mix'])*z+p['mix']*vv-p['alpha']*lp).argmax(1)
        if lo%262144==0:print('full',lo,len(x),flush=True)
    assert mismatches/len(base)<1e-4,mismatches
    for ar in arrays.values():ar.flush()
    y=np.load(frm/'y.npy');day=np.load(frm/'day.npy')
    res={k:summarize(y,day,ar,base) for k,ar in dict(arrays,original=base,public=pub).items()}
    res['diagnostics']=dict(n=len(x),days=len(np.unique(day)),cpu_original_disagreements=mismatches,
                            top1_correct_either=float(np.mean((y==base)|(y==pub))))
    (out/'scores.json').write_text(json.dumps(res,indent=2));print('FULL DONE',res['disagreement_gate_accuracy']['accuracy'],flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=3):main()
