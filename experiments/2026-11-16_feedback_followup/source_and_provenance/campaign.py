"""A100 follow-up campaign. Historical evaluation is explicitly retrospective."""
from pathlib import Path
import sys,json,time,hashlib,argparse,gc,math,traceback
import numpy as np
import torch
import xgboost as xgb
from torch import nn
from torch.nn import functional as F
from core import Classifier,metric,calibration,dump,setup
from features import stats69,packet_features
from context_model import ContextClassifier,forward_neural
from fit_bias import fit
from prepare import priority
H=Path('/content/review53');O=H/'followup';O.mkdir(exist_ok=True);C=53
setup(4);torch.backends.cuda.matmul.allow_tf32=False
CLASSES=json.loads((H/'assets/classes_manifest.json').read_text())['classes']
def data(name):
    p=H/'data'/name
    return {k:np.load(p/f'{k}.npy',mmap_mode='r') for k in ['X','s','y','id','month','day']}
def ix_probe(d,rate=.25):return np.flatnonzero(priority(d['id'])<rate)
def selected(track):
    from frozen.inference_api import Predictor
    return Predictor(track,device='cuda',version='new',bundle=H/'frozen')
def load_base(arm='with_ipt'):
    ck=torch.load(H/'assets'/f'position_{arm}.pt',map_location='cpu',weights_only=True);c=ck['config']
    m=Classifier(c['seed'],arm,c['readout'],'scratch',c['bn_mode']);m.load_state_dict(ck['state']);return m.cuda(),c
@torch.inference_mode()
def infer(m,d,ix=None,mode='packet',transform=None):
    if ix is None:ix=np.arange(len(d['y']))
    z=np.empty((len(ix),C),'f4');m.eval()
    for lo in range(0,len(ix),2048):
        j=ix[lo:lo+2048];x=np.array(d['X'][j],dtype='f4');s=np.asarray(d['s'][j],dtype='f4')
        if transform is not None:x,s=transform(x,s)
        xx=torch.as_tensor(x,device='cuda')
        if mode=='joint':zz=m(xx,torch.as_tensor(stats69(s,m.arm),device='cuda'))
        elif mode=='capacity':zz=m(xx,torch.as_tensor(packet_features(x,m.arm)@m.projection,device='cuda'))
        else:zz=m(xx)
        z[lo:lo+len(j)]=zz.float().cpu().numpy()
    assert np.isfinite(z).all();return z
def tpred(tree,f):
    try:
        import cupy as cp
        return cp.asnumpy(tree.inplace_predict(cp.asarray(f),predict_type='margin'))
    except ImportError:return tree.predict(xgb.DMatrix(f,nthread=4),output_margin=True)
def tree_infer(tree,d,ix=None,kind='stats',arm='with_ipt',transform=None):
    if ix is None:ix=np.arange(len(d['y']))
    z=np.empty((len(ix),C),'f4')
    for lo in range(0,len(ix),65536):
        j=ix[lo:lo+65536];x=np.array(d['X'][j],dtype='f4');s=np.array(d['s'][j],dtype='f4')
        if transform is not None:x,s=transform(x,s)
        if kind=='stats':f=stats69(s,arm)
        elif kind=='packet':f=packet_features(x,arm)
        elif kind=='raw':f=np.concatenate([x[:,2]/1500,x[:,1],np.log1p(x[:,0])/12],1)
        else:raise ValueError(kind)
        z[lo:lo+len(j)]=tpred(tree,f)
    return z
def frozen_logits(split):
    paths={k:O/f'{split}_{k}.npy' for k in ['neural','tree']}
    if all(p.exists() for p in paths.values()):return {k:np.load(p,mmap_mode='r') for k,p in paths.items()}
    d=data(split);p=selected('whole_flow_with_ipt')
    if not paths['neural'].exists():np.save(paths['neural'],infer(p.cnn,d,mode='joint'))
    if not paths['tree'].exists():np.save(paths['tree'],tree_infer(p.tree,d))
    del p;gc.collect();torch.cuda.empty_cache()
    return {k:np.load(p,mmap_mode='r') for k,p in paths.items()}
def slim(m):return {k:v for k,v in m.items() if k!='confusion'}
def e01():
    if (O/'e01.json').exists():return
    start=time.monotonic();cal=data('calibration');test=data('confirmation');val=data('selection')
    cz=frozen_logits('calibration');tz=frozen_logits('confirmation')
    c=.75*cz['neural']+.25*cz['tree'];z=.75*tz['neural']+.25*tz['tree']
    p=selected('whole_flow_with_ipt');g=np.searchsorted(p.bounds,(test['X'][:,1]!=0).sum(1))
    stored=(z+p.bias[g]).argmax(1);fm=metric(test['y'],stored)
    # The original strict reproduction failed and remains recorded in campaign.log.
    # This comparison is an A100 re-evaluation of the same artifacts, not bit-exact reproduction.
    diag=json.loads((O/'parity_diagnostic.json').read_text())
    assert diag['direct_inference_vs_campaign_disagreements']==0
    assert abs(diag['historical_f1']-.894755430026016)<1e-12
    assert abs(fm['macro_f1']-diag['a100_f1'])<1e-12
    np.save(O/'confirmation_selected_predictions.npy',stored.astype('i2'))
    pop=np.array(json.loads((H/'data/train/manifest.json').read_text())['train_population'],dtype='f8');pop/=pop.sum()
    q=np.sqrt(pop);q/=q.sum();direction=np.log(np.maximum(pop,1e-9))-(.75*np.log(np.maximum(q,1e-9))+.25*np.log(1/C))
    grid=[]
    for alpha in [0,.25,.5,.75,1,1.5,2]:grid.append(dict(alpha=alpha,f1=metric(cal['y'],(c+alpha*direction).argmax(1))['macro_f1']))
    alpha=max(grid,key=lambda r:(r['f1'],-r['alpha']))['alpha'];b=alpha*direction
    # Recover the original class-only ablation from saved pre-confirmation candidates.
    original=json.loads((H/'original_candidate_metrics.json').read_text())
    options=original['bias_options'];class_b=np.array(next(r['bias'] for r in options if r['strength']==0))
    scores={'raw':slim(metric(test['y'],z.argmax(1))),
            'fixed_prior_reference':slim(metric(test['y'],(z+direction).argmax(1))),
            'calibration_selected_prior':slim(metric(test['y'],(z+b).argmax(1))),
            'historical_class_bias':slim(metric(test['y'],(z+class_b[g]).argmax(1))),
            'historical_length_bias':slim(fm),
            'neural_raw':slim(metric(test['y'],tz['neural'].argmax(1))),
            'tree_raw':slim(metric(test['y'],tz['tree'].argmax(1)))}
    # Comparable calibration-only class correction for component ablations.
    for k in ['neural','tree']:
        sk=q if k=='neural' else np.full(C,1/C);corr=calibration(cz[k],cal['y'],pop,sk);bb,_=fit(cz[k],cal['y'],corr['bias'])
        scores[k+'_class_calibrated']=slim(metric(test['y'],(tz[k]+bb).argmax(1)))
    dump(O/'e01.json',dict(cohort='historical M novel-pattern confirmation',rows=len(test['y']),fixed_model_parity=False,same_frozen_artifacts=True,numerical_reproduction=diag,prior_rule='log target M population minus weighted log sampling priors; heuristic for mixed logits',prior_alpha=alpha,calibration_grid=grid,scores=scores,elapsed=time.monotonic()-start))
    print('E01_COMPLETE',{k:round(v['macro_f1']*100,4) for k,v in scores.items()},flush=True)
def e06():
    if (O/'e06.json').exists():return
    from sklearn.metrics import average_precision_score,roc_curve,precision_recall_curve
    cal=data('calibration');test=data('confirmation');a=frozen_logits('calibration');b=frozen_logits('confirmation');p=selected('whole_flow_with_ipt')
    cg=np.searchsorted(p.bounds,(cal['X'][:,1]!=0).sum(1));tg=np.searchsorted(p.bounds,(test['X'][:,1]!=0).sum(1))
    cs=.75*a['neural']+.25*a['tree']+p.bias[cg];ts=.75*b['neural']+.25*b['tree']+p.bias[tg]
    result=[]
    for name in ['usercentrics','google-imasdk','google-drive','facebook-messenger','google-translate','joinhoney','google-docs','google-fonts']:
        k=CLASSES.index(name);cy=cal['y']==k;ty=test['y']==k
        # Margin against all 52 alternatives, preserving natural class frequency.
        cother=np.max(np.concatenate([cs[:,:k],cs[:,k+1:]],1),1);tother=np.max(np.concatenate([ts[:,:k],ts[:,k+1:]],1),1)
        cm=cs[:,k]-cother;tm=ts[:,k]-tother
        fpr,tpr,thr=roc_curve(cy,cm,drop_intermediate=False);policies=[]
        for target in [.01,.001,.0001]:
            valid=np.flatnonzero(fpr<=target);j=valid[np.argmax(tpr[valid])];threshold=float(thr[j]);pr=tm>=threshold
            tp=int((pr&ty).sum());fp=int((pr&~ty).sum());fn=int((~pr&ty).sum())
            policies.append(dict(target_calibration_fpr=target,threshold=threshold if np.isfinite(threshold) else None,tp=tp,fp=fp,fn=fn,precision=tp/max(tp+fp,1),recall=tp/max(int(ty.sum()),1),observed_fpr=fp/int((~ty).sum()),false_calls_per100k=fp/len(ty)*100000))
        pp,rr,tt=precision_recall_curve(ty,tm);ii=np.linspace(0,len(pp)-1,200,dtype=int)
        result.append(dict(service=name,support=int(ty.sum()),negative=int((~ty).sum()),average_precision=float(average_precision_score(ty,tm)),operating_points=policies,pr_curve=dict(precision=pp[ii].tolist(),recall=rr[ii].tolist())))
        print('E06_SERVICE',name,result[-1]['average_precision'],flush=True)
    dump(O/'e06.json',dict(cohort='historical confirmation',score='class margin after frozen F1 bias; not calibrated probability',threshold_fit='historical calibration only',multiclass_rejection_policy_implemented=False,services=result))
def e07_e08():
    if (O/'e07_e08.json').exists():return
    d=data('confirmation');ix=ix_probe(d,.1);y=d['y'][ix];p=selected('first30_no_ipt');rows=[]
    for n in [5,10,15,20,30]:
        def trunc(x,s):x[:,:,n:]=0;return x,s
        z=infer(p.cnn,d,ix,transform=trunc);length=np.minimum((d['X'][ix,1]!=0).sum(1),n);g=np.searchsorted(p.bounds,length);pred=(z+p.bias[g]).argmax(1)
        wait=(np.array(d['X'][ix,0,:n],dtype='f8')).sum(1)
        rows.append(dict(n=n,metrics=slim(metric(y,pred)),observed_prefix_duration_ms_quantiles=np.quantile(wait,[.5,.9,.95,.99]).tolist()))
        print('E07_PREFIX',n,rows[-1]['metrics']['macro_f1'],flush=True)
    del p;gc.collect();torch.cuda.empty_cache()
    # One-feature corruption, explicitly not a consistent entire-network time transform.
    p=selected('whole_flow_with_ipt');stress=[]
    for factor in [1,.25,4]:
        def change(x,s):x[:,0]=np.clip(x[:,0]*factor,0,65000);return x,s
        zz=infer(p.cnn,d,ix,mode='joint',transform=change);tt=np.asarray(frozen_logits('confirmation')['tree'][ix]);g=np.searchsorted(p.bounds,(d['X'][ix,1]!=0).sum(1))
        pred=(.75*zz+.25*tt+p.bias[g]).argmax(1);stress.append(dict(factor=factor,metrics=slim(metric(y,pred))))
        print('E08_IPT_ONLY',factor,stress[-1]['metrics']['macro_f1'],flush=True)
    dump(O/'e07_e08.json',dict(rows=len(ix),selection_rule='fixed ID priority<0.1 of historical confirmation; no class balancing',prefix_model='frozen selected first30_no_ipt',prefix_scope='offline prefix sensitivity using stored length-specific bias, not calibrated real-time timeout policy',wait_scope='canonical clipped PPI prefix duration excludes timeout and export latency',prefix=rows,stress=stress,stress_scope='PPI timing corruption with whole-flow statistics unchanged; not a consistent physical time-scaling model'))
def train_tree(kind):
    out=O/('tree_'+kind);out.mkdir(exist_ok=True)
    if (out/'result.json').exists():return
    td=data('train');ti=np.load(H/'data/train/cap30000.npy');cal=data('calibration');ci=ix_probe(cal);val=data('selection');vi=ix_probe(val,.1);test=data('confirmation')
    def fs(d,ix):
        x=np.asarray(d['X'][ix],dtype='f4')
        if kind=='stats':return stats69(d['s'][ix],'with_ipt')
        if kind=='packet':return packet_features(x,'with_ipt')
        return np.concatenate([x[:,2]/1500,x[:,1],np.log1p(x[:,0])/12],1)
    y=np.array(td['y'][ti]);sup=np.bincount(y,minlength=C);w=(len(y)/(C*sup))[y].astype('f4');fx=fs(td,ti);vf=fs(val,vi)
    tr=xgb.QuantileDMatrix(fx,label=y,weight=w,max_bin=128,nthread=4);va=xgb.QuantileDMatrix(vf,label=val['y'][vi],ref=tr,max_bin=128,nthread=4)
    params=dict(objective='multi:softprob',num_class=C,device='cuda',tree_method='hist',max_bin=128,max_depth=7,eta=.05,subsample=.8,colsample_bytree=.8,min_child_weight=10,reg_lambda=5,seed=20261116,nthread=4)
    dump(out/'protocol.json',dict(features=kind,train_rows=len(ti),train_ids_sha256=hashlib.sha256(np.asarray(td['id'][ti],dtype='<i8').tobytes()).hexdigest(),params=params,round_candidates=[200,400],choice='calibrated Macro-F1 on fixed selection probe',calibration_rows=len(ci),selection_rows=len(vi),evaluation='historical confirmation'))
    model=xgb.Booster(params,[tr]);candidates=[];pop=np.array(json.loads((H/'data/train/manifest.json').read_text())['train_population'],dtype='f8');pop/=pop.sum()
    for step in range(400):
        model.update(tr,step)
        if (step+1)%50==0:print('TREE_TRAIN',kind,step+1,flush=True)
        if step+1 in [200,400]:
            cz=tree_infer(model,cal,ci,kind);vz=tree_infer(model,val,vi,kind);b,_=fit(cz,cal['y'][ci],calibration(cz,cal['y'][ci],pop,np.full(C,1/C))['bias']);m=metric(val['y'][vi],(vz+b).argmax(1))
            candidates.append(dict(rounds=step+1,bias=b.tolist(),selection_f1=m['macro_f1']));model.save_model(out/f'model_{step+1}.ubj')
    best=max(candidates,key=lambda r:(r['selection_f1'],-r['rounds']));model.load_model(out/f'model_{best["rounds"]}.ubj');model.set_param({'device':'cuda','nthread':4})
    del tr,va,fx,vf;gc.collect();z=tree_infer(model,test,kind=kind);m=metric(test['y'],(z+np.array(best['bias'])).argmax(1));np.save(out/'predictions.npy',(z+np.array(best['bias'])).argmax(1).astype('i2'))
    dump(out/'result.json',dict(candidates=candidates,selected=best,evaluation=slim(m)));print('TREE_COMPLETE',kind,m['macro_f1'],flush=True)
def paired(kind,seed):
    out=O/f'paired_{kind}_{seed}';out.mkdir(exist_ok=True)
    if (out/'result.json').exists():return
    td=data('train');ix=np.load(H/'data/train/cap100000.npy');x=np.asarray(td['X'][ix],dtype='f4');y=np.array(td['y'][ix],dtype='i8')
    base,config=load_base();torch.manual_seed(seed)
    if kind=='baseline':m=base;f=None
    else:
        m=ContextClassifier({**config,'context_scope':'stats','context_seed':seed},'with_ipt').cuda();m.base.load_state_dict(base.state_dict());del base
        if kind=='joint':f=stats69(td['s'][ix],'with_ipt')
        else:
            width=packet_features(x[:1],'with_ipt').shape[1];R=np.random.default_rng(20261116).normal(size=(width,69)).astype('f4')/math.sqrt(width);m.projection=R
            f=np.empty((len(x),69),'f4')
            for lo in range(0,len(x),65536):f[lo:lo+65536]=packet_features(x[lo:lo+65536],'with_ipt')@R
    buckets=[np.flatnonzero(y==c) for c in range(C)];pop=np.array(json.loads((H/'data/train/manifest.json').read_text())['train_population'],dtype='f8');pop/=pop.sum();q=np.sqrt(pop);q/=q.sum()
    params=[dict(params=m.parameters(),lr=5e-5)] if kind=='baseline' else [dict(params=m.base.parameters(),lr=5e-5),dict(params=[p for n,p in m.named_parameters() if not n.startswith('base.')],lr=5e-4)]
    opt=torch.optim.AdamW(params,weight_decay=.01);rng=np.random.default_rng(seed);torch.manual_seed(seed);order=hashlib.sha256();steps=16000
    dump(out/'protocol.json',dict(kind=kind,seed=seed,steps=steps,batch=128,train_rows=len(ix),parameters=sum(p.numel() for p in m.parameters()),initial_checkpoint_sha256=hashlib.file_digest((H/'assets/position_with_ipt.pt').open('rb'),'sha256').hexdigest(),scope='conditional continuation repeat on M training; fixed historical tree; not full training-seed variance',packet_projection_seed=20261116 if kind=='capacity' else None,confirmation_for_selection=False))
    start=time.monotonic()
    for step in range(1,steps+1):
        labels=np.minimum(np.searchsorted(np.cumsum(q),rng.random(128)),52);u=rng.random(128);j=np.array([buckets[c][min(int(v*len(buckets[c])),len(buckets[c])-1)] for c,v in zip(labels,u)]);order.update(ix[j].tobytes())
        m.train();rate=min(1,step/500)*(.01+.99*(1+math.cos(math.pi*step/steps))/2)
        for pg,lr in zip(opt.param_groups,[5e-5,5e-4]):pg['lr']=lr*rate
        xx=torch.as_tensor(x[j],device='cuda');z=m(xx) if kind=='baseline' else m(xx,torch.as_tensor(f[j],device='cuda'));loss=F.cross_entropy(z,torch.as_tensor(y[j],device='cuda'))
        opt.zero_grad(set_to_none=True);loss.backward();norm=nn.utils.clip_grad_norm_(m.parameters(),5);opt.step();assert torch.isfinite(loss) and torch.isfinite(norm)
        if step%2000==0:print('PAIRED_TRAIN',kind,seed,step,round(time.monotonic()-start,1),flush=True)
    projection=getattr(m,'projection',None)
    torch.save(dict(state=m.state_dict(),config=config,kind=kind,seed=seed,projection=torch.as_tensor(projection) if projection is not None else None),out/'model.pt');del x,f,opt;gc.collect()
    cal=data('calibration');ci=ix_probe(cal);val=data('selection');vi=ix_probe(val,.1);test=data('confirmation');mode='packet' if kind=='baseline' else kind
    cz=infer(m,cal,ci,mode);tz=infer(m,test,mode=mode)
    ct=np.asarray(frozen_logits('calibration')['tree'][ci]);tt=frozen_logits('confirmation')['tree'];cb=.75*cz+.25*ct;tb=.75*tz+.25*tt
    b,_=fit(cb,cal['y'][ci],calibration(cb,cal['y'][ci],pop,q)['bias']);pred=(tb+b).argmax(1);mtr=metric(test['y'],pred)
    np.save(out/'predictions.npy',pred.astype('i2'));dump(out/'result.json',dict(seed=seed,kind=kind,batch_order_sha256=order.hexdigest(),evaluation=slim(mtr),bias=b.tolist(),elapsed_seconds=time.monotonic()-start));print('PAIRED_COMPLETE',kind,seed,mtr['macro_f1'],flush=True)
def main():
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['e01','e06','e07','tree','paired']);p.add_argument('--kind');p.add_argument('--seed',type=int);a=p.parse_args()
    if a.phase=='e01':e01()
    elif a.phase=='e06':e06()
    elif a.phase=='e07':e07_e08()
    elif a.phase=='tree':train_tree(a.kind)
    else:paired(a.kind,a.seed)
if __name__=='__main__':main()
