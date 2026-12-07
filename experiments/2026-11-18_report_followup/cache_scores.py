"""Extract scores from immutable final models; never updates their weights."""
from pathlib import Path
import sys,json,time,hashlib,gc
import numpy as np
import torch
import xgboost as xgb

H=Path(__file__).resolve().parent;OLD=H.parent/'2026-11-15_weak8_colab'
BUNDLE=OLD/'model_bundle';sys.path.insert(0,str(BUNDLE))
from inference_api import Predictor
from context_model import forward_neural
from features import stats69
from core import setup
setup(2)
def priority(ids):
    z=ids.astype('u8')+np.uint64(202611150053)
    z=(z^(z>>np.uint64(30)))*np.uint64(0xbf58476d1ce4e5b9);z=(z^(z>>np.uint64(27)))*np.uint64(0x94d049bb133111eb)
    return (z^(z>>np.uint64(31))).astype('f8')/2**64

def inputs(split):
    if split=='calibration':
        d=H.parent/'2026-11-15_target90_colab/data'
        ix=np.load(d/'calibration_probe.npy')
        return {k:np.load(d/f'{name}.npy',mmap_mode='r')[ix] for k,name in [('X','X'),('s','flowstats37'),('y','y'),('id','id'),('month','month')]}
    d=OLD/'data'/split
    ids=np.load(d/'id.npy',mmap_mode='r')
    ix=np.flatnonzero(priority(ids)<.05) if split=='selection' else slice(None)
    return {k:np.load(d/f'{k}.npy',mmap_mode='r')[ix] for k in ['X','s','y','id','month','day']}

@torch.inference_mode()
def run():
    early=Predictor('first30_no_ipt',version='new',bundle=BUNDLE)
    final=Predictor('whole_flow_with_ipt',version='new',bundle=BUNDLE)
    for split in ['calibration','selection','confirmation']:
        out=H/'scores'/split;out.mkdir(parents=True,exist_ok=True)
        if (out/'complete.json').exists():continue
        d=inputs(split);n=len(d['y']);start=time.monotonic()
        for k in ['y','id','month','day']:
            if k in d:np.save(out/f'{k}.npy',d[k])
        np.save(out/'length.npy',(d['X'][:,1]!=0).sum(1).astype('u1'))
        arrays={k:np.lib.format.open_memmap(out/f'{k}.npy',mode='w+',dtype='f4',shape=(n,53)) for k in ['initial','neural','tree']}
        for lo in range(0,n,8192):
            hi=min(lo+8192,n);xx=np.asarray(d['X'][lo:hi],dtype='f4');ss=np.asarray(d['s'][lo:hi],dtype='f4')
            for pos in range(0,len(xx),512):
                x=torch.as_tensor(xx[pos:pos+512]);s=ss[pos:pos+512];sl=slice(lo+pos,lo+pos+len(x))
                arrays['initial'][sl]=early.cnn(x).numpy()
                arrays['neural'][sl]=forward_neural(final.cnn,x,s).numpy()
            arrays['tree'][lo:hi]=final.tree.predict(xgb.DMatrix(stats69(ss,'with_ipt'),nthread=2),output_margin=True)
            if lo//8192%8==0:print('SCORES',split,hi,n,round(time.monotonic()-start,1),flush=True)
        for a in arrays.values():a.flush();assert np.isfinite(a).all()
        length=np.load(out/'length.npy');e=(arrays['initial']+early.bias[np.searchsorted(early.bounds,length)]).argmax(1)
        f=(.75*arrays['neural']+.25*arrays['tree']+final.bias[np.searchsorted(final.bounds,length)]).argmax(1)
        np.save(out/'initial_prediction.npy',e.astype('i2'));np.save(out/'final_prediction.npy',f.astype('i2'))
        record=dict(rows=n,elapsed=time.monotonic()-start,ids_sha256=hashlib.sha256(np.asarray(d['id'],dtype='<i8').tobytes()).hexdigest(),source='frozen final model bundle',selection_rule='historical calibration_probe' if split=='calibration' else 'priority(id)<0.05' if split=='selection' else 'all historical confirmation')
        if split=='confirmation':
            record['historical_prediction_disagreements']={name:int(np.sum(p!=np.load(OLD/f'evaluation/confirmation/{track}/predictions.npy'))) for name,p,track in [('initial',e,'first30_no_ipt'),('final',f,'whole_flow_with_ipt')]}
        (out/'complete.json').write_text(json.dumps(record,indent=2)+'\n');print('SCORES_COMPLETE',split,record,flush=True)
        del d,arrays;gc.collect()

if __name__=='__main__':run()
