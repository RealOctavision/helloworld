"""Eight one-vs-rest experts; negatives include every other label.

No oracle routing: all samples receive all eight scores, then still compete
with the other 45 labels. Data stays fixed; additional optimization is explicit.
"""
from pathlib import Path
import argparse,time,json,gc,hashlib
import numpy as np,torch,xgboost as xgb
from experiment import load,probe,cnn_cache,setup,dump,metric
from features import features
H=Path(__file__).resolve().parent
WEAK=['usercentrics','google-imasdk','google-drive','facebook-messenger','google-translate','joinhoney','google-docs','google-fonts']
def threshold(z,y):
    order=np.argsort(-z,kind='stable');s=z[order];tp=np.cumsum(y[order]);den=y.sum()+np.arange(1,len(y)+1)
    score=2*tp/den;ends=np.r_[s[:-1]>s[1:],True];score[~ends]=-1;k=int(score.argmax())
    t=float((float(s[k])+float(s[k+1]))/2) if k+1<len(s) else float(s[k]-1e-5)
    return t,float(score[k])
def combine(base,binary,weak,thresholds,alpha):
    if alpha==0:return base.copy()
    result=base.copy()
    for j,c in enumerate(weak):
        temp=base[:,c].copy();base[:,c]=-np.inf;other=base.max(1);base[:,c]=temp
        result[:,c]=other+(1-alpha)*(temp-other)+alpha*(binary[:,j]-thresholds[j])
    return result
def predict(m,d,ix,arm):
    out=np.empty(len(ix),'f4')
    for lo in range(0,len(ix),32768):
        i=ix[lo:lo+32768];out[lo:lo+len(i)]=m.predict(xgb.DMatrix(features(d['X'][i],d['s'][i],arm,'hybrid'),nthread=2),output_margin=True)
    return out
def main():
    p=argparse.ArgumentParser();p.add_argument('--arm',required=True);a=p.parse_args();assert torch.cuda.is_available();setup(2)
    start=time.monotonic();out=H/'specialists'/a.arm;out.mkdir(parents=True,exist_ok=True);assert not (out/'complete.json').exists()
    names=json.loads((H/'assets/classes_manifest.json').read_text())['classes'];weak=[names.index(n) for n in WEAK]
    d=load('train');ix=np.load(H/'data/train/cap30000.npy');y=np.array(d['y'][ix]);support=np.bincount(y,minlength=53)
    cal=load('calibration');val=load('selection');ci=probe(cal);vi=probe(val);cy=np.array(cal['y'][ci]);vy=np.array(val['y'][vi]);cz=np.empty((len(ci),8),'f4');vz=np.empty((len(vi),8),'f4')
    params=dict(objective='binary:logistic',device='cuda',tree_method='hist',max_depth=7,max_bin=128,eta=.05,subsample=.8,colsample_bytree=.8,min_child_weight=10,reg_lambda=5,seed=5815,nthread=2)
    dump(out/'protocol.json',dict(arm=a.arm,weak=WEAK,classes=weak,train_rows=len(ix),train_ids_sha256=hashlib.sha256(np.asarray(d['id'][ix],dtype='<i8').tobytes()).hexdigest(),params=params,rounds=500,positive_mass=.5,negative_mass='uniform mass over other52 classes, total.5',scope='whole_flow',confirmation_accessed=False))
    f=features(d['X'][ix],d['s'][ix],a.arm,'hybrid')
    for j,c in enumerate(weak):
        path=out/f'{c}.ubj'
        if not path.exists():
            binary=(y==c).astype('f4');w=(len(y)/(104*support))[y].astype('f4');w[y==c]=len(y)/(2*support[c])
            # Rebuild weighted quantile cuts per expert: rare positive values
            # must not disappear inside cuts dominated by negative examples.
            tr=xgb.QuantileDMatrix(f,label=binary,weight=w,max_bin=128,nthread=2)
            m=xgb.Booster(params,[tr])
            for i in range(500):
                m.update(tr,i)
                if (i+1)%100==0:print('SPECIALIST_TRAIN',a.arm,names[c],i+1,round(time.monotonic()-start,1),flush=True)
            m.save_model(path);del tr;gc.collect()
        else:m=xgb.Booster(params);m.load_model(path)
        cz[:,j]=predict(m,cal,ci,a.arm);vz[:,j]=predict(m,val,vi,a.arm);del m;gc.collect()
    del f;gc.collect();np.save(out/'calibration_probe.npy',cz);np.save(out/'selection_probe.npy',vz)
    # Base chosen from the two whole-flow feature candidates on selection only.
    bases=[]
    for scope in ['stats','hybrid']:
        run=f'{scope}_{a.arm}_d7_r400';sel=json.loads((H/'runs'/run/'screen.json').read_text())['selected'];bases.append(dict(**sel,run=run,scope=scope))
    rec=max(bases,key=lambda r:r['macro_f1']);w=rec['tree_weight'];kind=rec['cnn'];bias=np.array(rec['bias'],dtype='f4')
    base={}
    for split,indices in [('calibration',ci),('selection',vi)]:base[split]=(1-w)*cnn_cache(split,indices,a.arm,kind)+w*np.load(H/'runs'/rec['run']/f'{split}_probe.npy')+bias
    ts=[threshold(cz[:,j],cy==c)[0] for j,c in enumerate(weak)];rows=[]
    for alpha in [0.,.25,.5,.75,1.]:
        z=combine(base['selection'],vz,weak,ts,alpha);m=metric(vy,z.argmax(1));rows.append(dict(alpha=alpha,macro_f1=m['macro_f1'],f1=m['f1'],accuracy=m['accuracy']))
        print('SPECIALIST_SELECT',a.arm,alpha,100*m['macro_f1'],flush=True)
    dump(out/'complete.json',dict(base=rec,thresholds=ts,weak=weak,candidates=rows,selected=max(rows,key=lambda r:(r['macro_f1'],-r['alpha'])),elapsed=time.monotonic()-start,confirmation_accessed=False))
if __name__=='__main__':main()
