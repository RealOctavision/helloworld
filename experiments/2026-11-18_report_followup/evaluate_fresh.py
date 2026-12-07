"""One frozen evaluation of reserved ORIG patterns. No fitting or selection."""
from pathlib import Path
import sys, time, json, hashlib, tarfile, gc
import numpy as np
H=Path('/content/revision53'); F=H/'fresh'; O=H/'fresh_results'

def digest(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def run():
    start=time.monotonic()
    while not (F/'ready.json').exists() or not (H/'capacity/ready.json').exists():
        if time.monotonic()-start>6*3600:raise TimeoutError('Fresh evaluation waits exceeded six hours')
        time.sleep(15)
    O.mkdir(exist_ok=True)
    if (O/'complete.json').exists():return
    with tarfile.open(H/'frozen_minimal.tar.gz') as t:t.extractall(H,filter='data')
    freeze=json.loads((H/'fresh_policy_freeze.json').read_text()); B=H/'frozen'
    for name,sha in freeze['files'].items():
        p=H/name if name.endswith('_frozen.json') else B/name
        assert digest(p)==sha, name
    sys.path.insert(0,str(B));sys.path.insert(0,str(H))
    import torch,xgboost as xgb
    from inference_api import Predictor
    from context_model import forward_neural
    from features import stats69
    from core import setup
    from decision_rules import combine,margins,transition,metric
    setup(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    early=Predictor('first30_no_ipt',device='cuda',version='new',bundle=B)
    final=Predictor('whole_flow_with_ipt',device='cuda',version='new',bundle=B)
    update=json.loads((H/'update_frozen.json').read_text());fusion=json.loads((H/'fusion_frozen.json').read_text());order=json.loads((H/'order_frozen.json').read_text())
    d={p.stem:np.load(p,mmap_mode='r') for p in F.glob('*.npy')};n=len(d['y'])
    ready=json.loads((F/'ready.json').read_text())
    for key in ['y','id','gh']:assert digest(F/(key+'.npy'))==ready['files_sha256'][key]
    (O/'frozen_before_prediction.json').write_text(json.dumps(dict(freeze=freeze,cohort=ready,started_at_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),gpu=torch.cuda.get_device_name(0)),indent=2)+'\n')
    names=['initial','always','selected','cautious']+['fusion_'+k for k in fusion['selected_by_family']]+['order_'+r['order'] for r in order['candidates']]
    preds={k:np.lib.format.open_memmap(O/(k+'.npy'),mode='w+',dtype='i2',shape=(n,)) for k in names}
    with torch.inference_mode():
        for lo in range(0,n,8192):
            hi=min(lo+8192,n);x=np.array(d['X'][lo:hi],dtype='f4');s=np.array(d['s'][lo:hi],dtype='f4');zz={k:[] for k in ['initial','neural']}
            for j in range(0,len(x),1024):
                tx=torch.as_tensor(x[j:j+1024],device='cuda')
                zz['initial'].append(early.cnn(tx).cpu().numpy());zz['neural'].append(forward_neural(final.cnn,tx,s[j:j+1024]).cpu().numpy())
            z={k:np.concatenate(v) for k,v in zz.items()};z['tree']=final.tree.predict(xgb.DMatrix(stats69(s,'with_ipt'),nthread=2),output_margin=True)
            length=(x[:,1]!=0).sum(1);e=z['initial']+early.bias[np.searchsorted(early.bounds,length)];f=.75*z['neural']+.25*z['tree']+final.bias[np.searchsorted(final.bounds,length)]
            ep=e.argmax(1);fp=f.argmax(1);preds['initial'][lo:hi]=ep;preds['always'][lo:hi]=fp
            em=margins(e)/update['temperature_initial'];fm=margins(f)/update['temperature_final']
            for name in ['selected','cautious']:
                rule=update[name];preds[name][lo:hi]=fp if rule['kind']=='always' else np.where((fm-em>=rule['delta'])&(fm>=rule['min_final_margin']),fp,ep)
            for name,row in fusion['selected_by_family'].items():
                c,_=combine(z,name,row['tree_weight'],fusion['temperatures'],fusion['priors']);preds['fusion_'+name][lo:hi]=(c+np.asarray(row['selected']['bias'])).argmax(1)
            raw=.75*z['neural']+.25*z['tree']
            for row in order['candidates']:preds['order_'+row['order']][lo:hi]=(raw+np.asarray(row['selected']['bias'])).argmax(1)
            if lo==0:
                assert np.array_equal(ep[:128],early.predict(x[:128]))
                assert np.array_equal(fp[:128],final.predict(x[:128],s[:128]))
            if lo//8192%16==0:print('FRESH_INFER',hi,n,round(time.monotonic()-start,1),flush=True)
    for a in preds.values():a.flush()
    y=np.asarray(d['y']);days,di=np.unique(d['day'],return_inverse=True);w=np.asarray(d['bytes'],dtype='f8');truth_flow=np.bincount(y,minlength=53)/n;truth_bytes=np.bincount(y,weights=w,minlength=53)/w.sum()
    results={};day_cms={}
    for name,p in preds.items():
        cm=np.bincount(y.astype('i8')*53+p,minlength=53*53).reshape(53,53)
        dc=np.bincount(di*53*53+y*53+p,minlength=len(days)*53*53).reshape(len(days),53,53);day_cms[name]=dc
        results[name]=dict(**transition(y,preds['initial'],p),confusion=cm.tolist(),flow_share_error=float(.5*np.abs(np.bincount(p,minlength=53)/n-truth_flow).sum()),byte_share_error=float(.5*np.abs(np.bincount(p,weights=w,minlength=53)/w.sum()-truth_bytes).sum()),byte_weighted_accuracy=float(w[p==y].sum()/w.sum()),months={str(m):metric(y[d['month']==m],p[d['month']==m]) for m in np.unique(d['month'])})
    np.savez_compressed(O/'day_confusions.npz',days=days,**day_cms)
    rng=np.random.default_rng(20261118);sampling=rng.multinomial(len(days),np.full(len(days),1/len(days)),size=2000)
    def f1cm(cm):
        den=cm.sum(-1)+cm.sum(-2);return np.divide(2*np.diagonal(cm,axis1=-2,axis2=-1),den,out=np.zeros_like(den,dtype='f8'),where=den>0).mean(-1)
    cis={}
    for a,b in [('always','initial'),('selected','always'),('cautious','always'),('fusion_temperature','fusion_raw'),('fusion_probability','fusion_raw')]:
        delta=f1cm(np.tensordot(sampling,day_cms[a],axes=1))-f1cm(np.tensordot(sampling,day_cms[b],axes=1));cis[a+' minus '+b]=dict(delta=results[a]['macro_f1']-results[b]['macro_f1'],ci95=np.quantile(delta,[.025,.975]).tolist(),resampling_unit='collection day',samples=2000)
    summary=dict(rows=n,cohort=ready,models=results,paired_day_intervals=cis,policy_freeze_sha256=digest(H/'fresh_policy_freeze.json'),prediction_sha256={k:digest(O/(k+'.npy')) for k in names},elapsed=time.monotonic()-start,selected_policy='selected',selected_fusion=freeze['selected_fusion'],no_selection_on_fresh=True)
    (O/'complete.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    print('FRESH_COMPLETE',n,{k:round(v['macro_f1']*100,4) for k,v in results.items()},flush=True)

if __name__=='__main__':run()
