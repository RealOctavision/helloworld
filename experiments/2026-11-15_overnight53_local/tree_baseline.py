"""Packet-position boosting control, first30 metadata only, natural-F1 selection."""
import argparse
import lightgbm as lgb
from core import *

def features(x,arm):
    a=np.asarray(x,dtype='f4')
    # Keep size and direction distinct; no full-flow summaries or identifiers.
    v=[a[:,2],a[:,1]]
    if arm=='with_ipt':v+=[np.log1p(a[:,0])]
    return np.concatenate(v,axis=1)

def main():
    p=argparse.ArgumentParser();p.add_argument('--arm',required=True);p.add_argument('--cap',type=int,default=2000)
    p.add_argument('--source',default='xs');p.add_argument('--rounds',type=int,default=400);p.add_argument('--seed',type=int,default=815)
    a=p.parse_args();t=time.monotonic();out=HERE/'runs'/f'tree_{a.source}{a.cap}_{a.arm}_s{a.seed}'
    out.mkdir(parents=True,exist_ok=True);assert not (out/'protocol.json').exists()
    d=load_arrays();td=DATA if a.source=='xs' else HERE/'medium';meta=json.loads((td/'manifest.json').read_text())
    ix=np.load(td/f'train_cap{a.cap}.npy');tx=np.load(td/'X.npy',mmap_mode='r');ty=np.load(td/'y.npy',mmap_mode='r')
    x=features(tx[ix],a.arm);y=np.array(ty[ix]);counts=np.bincount(y,minlength=53)
    calix=np.load(DATA/'calibration_probe.npy');valix=np.load(DATA/'selection_probe.npy')
    calx=features(d['X'][calix],a.arm);valx=features(d['X'][valix],a.arm)
    caly=np.array(d['y'][calix]);valy=np.array(d['y'][valix])
    prior=np.array(meta['counts']['train']['support'] if a.source=='xs' else meta['train_support'],dtype='f8');prior/=prior.sum()
    pars=dict(objective='multiclass',num_class=53,learning_rate=.06,num_leaves=31,max_bin=255,min_data_in_leaf=30,
              lambda_l2=1.,feature_fraction=.9,verbosity=-1,num_threads=3,seed=a.seed,force_col_wise=True)
    dump(out/'protocol.json',dict(**vars(a),parameters=pars,train_rows=len(ix),train_indices_sha256=sha(td/f'train_cap{a.cap}.npy'),
        input='first30 packet sizes, directions and optional log1p(IPT); no identifiers',calibration_rows=len(calix),selection_rows=len(valix),test_accessed=False))
    ds=lgb.Dataset(x,label=y,weight=(len(y)/(53*counts[y])).astype('f4'),free_raw_data=False)
    model=None;history=[];best=-1;done=0
    for stop in sorted(set([min(100,a.rounds),min(200,a.rounds),a.rounds])):
        print('TREE_TRAIN',a.arm,stop,flush=True)
        model=lgb.train(pars,ds,num_boost_round=stop-done,init_model=model,keep_training_booster=True);done=stop
        cal=model.predict(calx,raw_score=True,num_threads=3).astype('f4');val=model.predict(valx,raw_score=True,num_threads=3).astype('f4')
        correction=calibration(cal,caly,prior,np.full(53,1/53))
        raw=metric(valy,val.argmax(1));corrected=metric(valy,(val+np.array(correction['bias'])).argmax(1))
        r=dict(step=stop,raw=raw,corrected=corrected,calibration=correction,elapsed=time.monotonic()-t);history.append(r)
        dump(out/'history.json',history)
        if corrected['macro_f1']>best:
            best=corrected['macro_f1'];model.save_model(str(out/'best.txt'))
            np.save(out/'calibration_logits.npy',cal);np.save(out/'selection_logits.npy',val);dump(out/'best_metrics.json',r)
        print('TREE_VALID',a.arm,stop,raw['macro_f1'],corrected['macro_f1'],'sec',round(time.monotonic()-t,1),flush=True)
    dump(out/'complete.json',dict(elapsed_seconds=time.monotonic()-t,best_selection_macro_f1=best,test_accessed=False))

if __name__=='__main__':main()
