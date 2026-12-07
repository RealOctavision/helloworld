"""Colab-only numeric versus categorical packet-value control.

Categorical values encode signed packet SIZE at each position, never identities.
All target statistics are internal to the training Pool. No eval_set is supplied.
"""
from pathlib import Path
import sys,argparse,json,time,gc,hashlib
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H/'catboost_deps'))
import numpy as np,torch,catboost
from catboost import CatBoostClassifier,Pool,FeaturesData
from experiment import load,probe,cnn_cache,screen
from features import features
from core import setup,dump
C=53
TOKENS=np.array([str(v).encode('ascii') for v in range(-1500,1501)],dtype=object)
def inputs(x,s,arm,kind):
    numeric=features(x,s,arm,'hybrid')
    signed=np.asarray(x[:,1]*x[:,2],dtype='i4')
    assert signed.min()>=-1500 and signed.max()<=1500 and np.isfinite(numeric).all()
    if kind=='numeric':return np.ascontiguousarray(np.concatenate([numeric,signed/1500],1),dtype='f4')
    return FeaturesData(num_feature_data=numeric,cat_feature_data=TOKENS[signed+1500])
def predict(model,d,ix,arm,kind):
    out=np.empty((len(ix),C),'f4')
    for lo in range(0,len(ix),32768):
        i=ix[lo:lo+32768]
        out[lo:lo+len(i)]=model.predict(Pool(inputs(d['X'][i],d['s'][i],arm,kind)),prediction_type='RawFormulaVal',thread_count=2)
    assert np.isfinite(out).all();return out
def main():
    p=argparse.ArgumentParser();p.add_argument('--arm',required=True,choices=['with_ipt','no_ipt']);p.add_argument('--kind',required=True,choices=['numeric','categorical']);p.add_argument('--rounds',type=int,default=600);p.add_argument('--pilot',action='store_true');a=p.parse_args()
    assert torch.cuda.is_available();setup(2);start=time.monotonic()
    name=f'cat_{a.kind}_{a.arm}_d8_r{a.rounds}'+('_pilot' if a.pilot else '')
    out=H/'runs'/name;out.mkdir(exist_ok=True,parents=True);assert not (out/'complete.json').exists()
    d=load('train');ti=np.load(H/'data/train/cap30000.npy')
    if a.pilot:ti=ti[::8]
    y=np.asarray(d['y'][ti],dtype='i8');support=np.bincount(y,minlength=C);assert (support>0).all()
    weights=(len(y)/(C*support))[y].astype('f4')
    params=dict(iterations=a.rounds,depth=8,learning_rate=.06,loss_function='MultiClass',classes_count=C,task_type='GPU',devices='0',random_seed=7815,
                thread_count=2,l2_leaf_reg=5,bootstrap_type='Bernoulli',subsample=.8,border_count=128,max_ctr_complexity=1,
                one_hot_max_size=2,counter_calc_method='SkipTest',allow_writing_files=False,verbose=50)
    protocol=dict(**vars(a),train_rows=len(ti),train_ids_sha256=hashlib.sha256(np.asarray(d['id'][ti],dtype='<i8').tobytes()).hexdigest(),params=params,
                  catboost=catboost.__version__,confirmation_accessed=False,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),input_features='same hybrid numeric + 30 signed-size values, represented as numeric or categorical')
    dump(out/'protocol.json',protocol);print('CAT_START',name,len(y),flush=True)
    pool=Pool(inputs(d['X'][ti],d['s'][ti],a.arm,a.kind),label=y,weight=weights)
    model=CatBoostClassifier(**params);model.fit(pool);model.save_model(str(out/'model.cbm'));dump(out/'effective_params.json',model.get_all_params());del pool;gc.collect()
    if a.pilot:
        z=predict(model,d,ti[:64],a.arm,a.kind);assert z.shape==(64,53)
        dump(out/'complete.json',dict(elapsed=time.monotonic()-start,pilot_only=True));print('CAT_PILOT_OK',round(time.monotonic()-start,1),flush=True);return
    cal=load('calibration');val=load('selection');ci=probe(cal);vi=probe(val)
    zc=predict(model,cal,ci,a.arm,a.kind);zv=predict(model,val,vi,a.arm,a.kind);del model;gc.collect()
    np.save(out/'calibration_probe.npy',zc);np.save(out/'selection_probe.npy',zv)
    prior=np.array(json.loads((H/'data/train/manifest.json').read_text())['train_population'],dtype='f8');prior/=prior.sum();rows=[]
    for cnn in ['mlp','position']:
        cc=cnn_cache('calibration',ci,a.arm,cnn);cv=cnn_cache('selection',vi,a.arm,cnn)
        for w in [.25,.5,.75,1.]:
            if cnn=='position' and w==1:continue
            rec=screen((1-w)*cc+w*zc,(1-w)*cv+w*zv,cal['y'][ci],val['y'][vi],prior)
            rec.update(cnn=cnn,tree_weight=w);rows.append(rec);print('CAT_SELECT',name,cnn,w,rec['macro_f1']*100,flush=True)
    best=max(rows,key=lambda r:r['macro_f1']);dump(out/'screen.json',dict(candidates=rows,selected=best));dump(out/'complete.json',dict(selected=best,elapsed=time.monotonic()-start,confirmation_accessed=False));print('CAT_DONE',name,best['macro_f1']*100,flush=True)
if __name__=='__main__':main()
