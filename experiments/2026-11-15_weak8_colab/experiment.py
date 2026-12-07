"""Colab-only controlled feature ablation. Confirmation is never opened here."""
from pathlib import Path
import argparse,json,time,gc,hashlib
import numpy as np
import torch
import xgboost as xgb
from core import Classifier,metric,calibration,setup,dump
from fit_bias import fit
from features import features
from prepare import priority
from context_model import ContextClassifier,forward_neural
HERE=Path(__file__).resolve().parent;DATA=HERE/'data';C=53
def load(split):return {k:np.load(DATA/split/f'{k}.npy',mmap_mode='r') for k in ['X','s','y','id','month','day','q','e'] if k not in ['q','e'] or (DATA/split/f'{k}.npy').exists()}
def probe(d):return np.flatnonzero(priority(d['id'])<.25)
def neural(arm,kind):
    ck=torch.load(HERE/'assets'/f'{kind}_{arm}.pt',map_location='cpu',weights_only=True);c=ck['config']
    m=(ContextClassifier(c,arm) if 'context_scope' in c else Classifier(c['seed'],arm,c['readout'],'scratch',c['bn_mode'])).cuda();m.load_state_dict(ck['state']);m.eval();return m
def cnn_cache(split,ix,arm,kind):
    out=HERE/'cache';out.mkdir(exist_ok=True);path=out/f'{split}_{kind}_{arm}.npy'
    if path.exists():return np.load(path,mmap_mode='r')
    d=load(split);m=neural(arm,kind);z=np.lib.format.open_memmap(path,mode='w+',dtype='f4',shape=(len(ix),C))
    with torch.inference_mode():
        for lo in range(0,len(ix),1024):
            i=ix[lo:lo+1024];z[lo:lo+len(i)]=forward_neural(m,torch.as_tensor(np.array(d['X'][i],dtype='f4'),device='cuda'),d['s'][i],d['q'][i] if 'q' in d else None,d['e'][i] if 'e' in d else None).cpu().numpy()
    z.flush();del m;torch.cuda.empty_cache();print('CNN_CACHE',split,kind,arm,len(ix),flush=True);return z
def tree_predict(m,d,ix,arm,scope):
    out=np.empty((len(ix),C),'f4')
    for lo in range(0,len(ix),32768):
        i=ix[lo:lo+32768];f=features(d['X'][i],d['s'][i],arm,scope,d['q'][i] if scope=='visible' else None)
        out[lo:lo+len(i)]=m.predict(xgb.DMatrix(f,nthread=2),output_margin=True)
    return out
def screen(cal,val,cy,vy,prior,start=None):
    cor=calibration(cal,cy,prior,np.full(C,1/C));base=np.array(cor['bias'],dtype='f4') if start is None else np.array(start,dtype='f4')
    b,trace=fit(cal,cy,base);rows=[]
    for shrink in [0.,.5,1.]:
        bias=base+shrink*(b-base);score=metric(vy,(val+bias).argmax(1));rows.append(dict(shrink=shrink,bias=bias.tolist(),macro_f1=score['macro_f1'],accuracy=score['accuracy'],f1=score['f1']))
    best=max(rows,key=lambda r:(r['macro_f1'],-r['shrink']));return best
def main():
    p=argparse.ArgumentParser();p.add_argument('--arm',required=True);p.add_argument('--scope',required=True,choices=['stats','packet','hybrid','ratios','visible']);p.add_argument('--rounds',type=int,default=400);p.add_argument('--depth',type=int,default=7);p.add_argument('--cap',type=int,choices=[30000,100000],default=30000);p.add_argument('--pool',choices=['train','train_augmented'],default='train');a=p.parse_args()
    assert torch.cuda.is_available(),'Training is authorized on Colab, not local.';setup(2);start=time.monotonic()
    suffix='_augmented' if a.pool=='train_augmented' else (f'_cap{a.cap}' if a.cap!=30000 else '')
    name=f'{a.scope}_{a.arm}_d{a.depth}_r{a.rounds}'+suffix;out=HERE/'runs'/name;out.mkdir(parents=True,exist_ok=True);assert not (out/'complete.json').exists()
    td=load(a.pool);ti=np.load(DATA/a.pool/('all.npy' if a.pool=='train_augmented' else f'cap{a.cap}.npy'));ty=np.array(td['y'][ti],dtype='i8');support=np.bincount(ty,minlength=C);w=(len(ty)/(C*support))[ty].astype('f4')
    prior=np.array(json.loads((DATA/'train/manifest.json').read_text())['train_population'],dtype='f8');prior/=prior.sum()
    cal=load('calibration');val=load('selection');ci=probe(cal);vi=probe(val);cy=np.array(cal['y'][ci]);vy=np.array(val['y'][vi])
    zcnn={s:{k:cnn_cache(s,ix,a.arm,k) for k in ['mlp','position']} for s,ix in [('calibration',ci),('selection',vi)]}
    params=dict(objective='multi:softprob',num_class=C,device='cuda',tree_method='hist',max_depth=a.depth,max_bin=128,eta=.05,subsample=.8,colsample_bytree=.8,min_child_weight=10,reg_lambda=5,seed=4815,nthread=2)
    arguments=vars(a).copy()
    if a.pool=='train_augmented':arguments['cap']=None;arguments['effective_caps']=json.loads((DATA/a.pool/'manifest.json').read_text())['caps']
    protocol=dict(**arguments,train_rows=len(ti),train_support=support.tolist(),train_ids_sha256=hashlib.sha256(np.asarray(td['id'][ti],dtype='<i8').tobytes()).hexdigest(),params=params,calibration_rows=len(ci),selection_rows=len(vi),confirmation_accessed=False,torch=torch.__version__,xgboost=xgb.__version__,device=torch.cuda.get_device_name(),source_sha256={f:hashlib.sha256((HERE/f).read_bytes()).hexdigest() for f in ['features.py','experiment.py']})
    dump(out/'protocol.json',protocol);print('START',name,'features',features(td['X'][:1],td['s'][:1],a.arm,a.scope,td['q'][:1] if a.scope=='visible' else None).shape[1],flush=True)
    if not (out/'model.ubj').exists():
        f=features(td['X'][ti],td['s'][ti],a.arm,a.scope,td['q'][ti] if a.scope=='visible' else None);tr=xgb.QuantileDMatrix(f,label=ty,weight=w,max_bin=128,nthread=2);del f;gc.collect()
        model=xgb.Booster(params,[tr])
        for i in range(a.rounds):
            model.update(tr,i)
            if (i+1)%20==0:print('TRAIN',name,i+1,round(time.monotonic()-start,1),flush=True)
        model.save_model(out/'model.ubj');del tr;gc.collect()
    else:model=xgb.Booster(params);model.load_model(out/'model.ubj')
    zcal=tree_predict(model,cal,ci,a.arm,a.scope);zval=tree_predict(model,val,vi,a.arm,a.scope);del model;gc.collect()
    np.save(out/'calibration_probe.npy',zcal);np.save(out/'selection_probe.npy',zval)
    # A bounded grid, all selected on new selection, no confirmation access.
    rows=[]
    for kind in ['mlp','position']:
        for weight in [0.,.25,.5,.75,1.]:
            if kind=='position' and weight==1:continue
            baseline=HERE/'cache'/f'baseline_{kind}_{a.arm}.json'
            if weight==0 and baseline.exists():selected=json.loads(baseline.read_text())
            else:
                c=(1-weight)*zcnn['calibration'][kind]+weight*zcal;v=(1-weight)*zcnn['selection'][kind]+weight*zval
                selected=screen(c,v,cy,vy,prior)
                if weight==0:dump(baseline,selected)
            selected.update(cnn=kind,tree_weight=weight);rows.append(selected)
            print('SELECT',name,kind,weight,round(selected['macro_f1']*100,4),flush=True)
    dump(out/'screen.json',dict(candidates=rows,selected=max(rows,key=lambda r:r['macro_f1'])))
    dump(out/'complete.json',dict(elapsed=time.monotonic()-start,confirmation_accessed=False,selected=max(rows,key=lambda r:r['macro_f1'])))
    print('DONE',name,round(time.monotonic()-start,1),flush=True)
if __name__=='__main__':main()
