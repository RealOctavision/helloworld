"""Apply the March-locked 500-label temporal update to independent, naturally occurring M flows."""
from strong500 import *
from pathlib import Path
import xgboost as xgb
from features import stats69
from compare import R
from chron_data import month
from hidden_state import P as ROOT
from forward_choices import estimates
from reserve import keys as signature

DEST=ROOT/'strong500_transfer';DEST.mkdir(exist_ok=True)
@torch.inference_mode()
def observed(base,tree,offset,x,s):
    features=stats69(s,'with_ipt');zbase=tree.inplace_predict(features,predict_type='margin')*.25+offset
    h=[];z=[]
    for lo in range(0,len(x),512):
        sl=slice(lo,lo+512);f=base.base.features(torch.from_numpy(x[sl].astype('f4')))
        meta=base.metadata(torch.from_numpy(features[sl]));both=torch.cat([base.packet(f),meta],1)
        h.append(F.normalize(both).numpy()*4);z.append((base.base.head(f)+base.residual(both)).numpy())
    return dict(x=x.astype('f4'),h=np.concatenate(h),z=(zbase+.75*np.concatenate(z)).astype('f4'))

def training(seed,mo,policy):
    base=ft.network(seed);pool=load(mo-1,'natural',seed);numeric=9511+SEEDS.index(seed)
    selected=acquire(pool,policy,numeric+mo)
    path=D/f'{mo}_{policy}_{seed}.npz'
    with np.load(path) as old:assert np.array_equal(old['selection'],selected)
    recent={k:v[selected] for k,v in pool.items()};archive=load(202412,'quota',seed)
    return base,recent,archive,numeric

def update_one(method,seed,mo,policy):
    base,recent,archive,num=training(seed,mo,policy)
    dst=DEST/f'{mo}_{seed}_{policy}_{method}.pt'
    fitted=copy.deepcopy(base)
    if dst.exists():
        fitted.load_state_dict(torch.load(dst,weights_only=True,map_location='cpu'));return base,fitted
    if method=='plain':
        support=ft.support_set(recent,archive,True)
        fitted=update(base,support,ft.fixed_inputs(base,support),'plain',len(recent['y']))
    else:fitted=fit_special(base,recent,archive,method,num)
    torch.save(fitted.state_dict(),dst)
    return base,fitted

def fixed_raw(seed):
    dir=R/seed/'past/whole';tree=xgb.Booster();tree.load_model(dir/'tree.ubj')
    bias=np.asarray(json.loads((dir/'frozen.json').read_text())['selected']['bias'],'f4')
    return tree,bias

class ForwardClassifier:
    def __init__(self,mo,seed,policy='natural',method='matched'):
        self.base,self.fitted=update_one(method,seed,mo,policy)
        self.tree,self.bias=fixed_raw(seed)
        ref=D/'ablations'/(policy+'_lock.json') if method=='geometry_only' else D/'lock.json'
        lock=json.loads(ref.read_text());self.o=(lock if method=='geometry_only' else lock[policy])[method]
    def predict(self,x,s):
        q=observed(self.base,self.tree,self.bias,x,s)
        changed=logits(self.fitted,ft.fixed_inputs(self.base,q))
        return (q['z']+self.o['mix']*(changed-q['z'])-self.o['tilt']*np.log(prior)).argmax(1)

def original_support():
    subset=[np.load(R/name/'gh.npy',mmap_mode='r').view('V16').ravel() for name in ('train_past','calibration','selection')]
    for mo in (202503,202504,202505):
        with np.load(CACHE/f'{mo}_fresh_data.npz') as old:subset.append(signature(old['x']))
    with np.load(CACHE/'202503_test_data.npz') as old:subset.append(signature(old['x']))
    return np.unique(np.concatenate(subset))
def evaluate(policy):
    methods=['plain','balanced','matched','geometry_only']
    hist=original_support();out={}
    for mo in (202504,202505):
        d=month(str(mo),'test',True);raw=d['x'];y=d['y'];day=d['day'];s=d['s']
        prev=load(mo-1,'natural',SEEDS[0]);arc=load(202412,'quota',SEEDS[0])
        source=np.unique(np.concatenate([hist,signature(prev['x']),signature(arc['x'])]))
        sig=signature(raw);pos=np.searchsorted(source,sig).clip(0,len(source)-1);keep=source[pos]!=sig
        raw,s,y,day=[a[keep] for a in (raw,s,y,day)]
        n=len(np.unique(day));draw=np.vstack([np.ones(n),np.random.default_rng(71225+mo).multinomial(n,np.full(n,1/n),size=1200)])
        preds={k:[] for k in methods};checks={}
        for seed in SEEDS:
            base=ft.network(seed);tree,bias=fixed_raw(seed);q=observed(base,tree,bias,raw,s);inputs=ft.fixed_inputs(base,q)
            # Rebuild the original held-out sampling order to verify direct raw inference against saved outputs.
            ref=load(mo,'fresh',seed)
            real=ft.fixed_inputs(base,ref);reference=D/f'{mo}_{policy}_{seed}.npz'
            for method in methods:
                pred_file=DEST/f'{mo}_{seed}_{policy}_{method}.npy'
                if pred_file.exists():preds[method].append(np.load(pred_file));continue
                c=ForwardClassifier(mo,seed,policy,method);o=c.o;z=logits(c.fitted,inputs)
                p=(q['z']+o['mix']*(z-q['z'])-o['tilt']*np.log(prior)).argmax(1).astype('u1')
                spot=np.linspace(0,len(y)-1,1500,dtype='i8');miss=int((c.predict(raw[spot],s[spot])!=p[spot]).sum());assert miss<=1,miss
                out_file=reference if method!='geometry_only' else D/'ablations'/f'{mo}_{policy}_{seed}.npz'
                with np.load(out_file) as st:
                    original=st[method][:384]
                    model=logits(c.fitted,tuple(v[:384] for v in real))
                    assert np.allclose(model,original,atol=5.e-4,rtol=.0001),float(np.max(abs(model-original)))
                checks[seed+'_'+method]=dict(checked_raw=len(spot),mismatches=miss,original_reference_logits=384)
                np.save(pred_file,p);preds[method].append(p)
                print('natural service transfer',mo,policy,seed,method,flush=True)
        metrics={};samples={}
        for k,ls in preds.items():samples[k]=estimates(y,np.stack(ls),day,draw)
        for k,z in samples.items():
            metrics[k]=dict(accuracy=z[0,0],macro_f1=z[0,1])
            for ctl in ('plain','balanced','geometry_only'):
                delta=100*(z-samples[ctl]);metrics[k]['vs_'+ctl]=dict(delta_pp=delta[0].tolist(),day95_pp=np.quantile(delta[1:],[.025,.975],axis=0).T.tolist())
        out[mo]=dict(incoming=len(d['y']),rows=len(y),days=n,classes=len(np.unique(y)),metrics=metrics,runtime_checks=checks)
        (DEST/(policy+'.json')).write_text(json.dumps(out,indent=2))
if __name__=='__main__':
    ft.setup(2)
    with threadpool_limits(limits=2):evaluate(sys.argv[1] if len(sys.argv)>1 else 'natural')
