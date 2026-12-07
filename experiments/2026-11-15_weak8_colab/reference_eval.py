"""Local fixed-model reference inference only. Never train here."""
from pathlib import Path
import argparse,sys,time,json
import numpy as np
HERE=Path(__file__).resolve().parent;PREV=HERE.parent/'2026-11-15_target90_colab'
sys.path.insert(0,str(PREV/'model_bundle'));sys.path.insert(1,str(PREV/'model_bundle/source'))
from inference_api import Predictor
from core import metric,setup,dump
def main():
 p=argparse.ArgumentParser();p.add_argument('--split',default='selection',choices=['selection','confirmation']);p.add_argument('--device',default='mps');a=p.parse_args();setup(4)
 if a.split=='confirmation':assert (HERE/'frozen.json').exists(),'Do not score before freezing all candidates.'
 d={k:np.load(HERE/'data'/a.split/f'{k}.npy',mmap_mode='r') for k in ['X','s','y','month']}
 for arm in ['no_ipt','with_ipt']:
  out=HERE/'reference'/a.split/arm;out.mkdir(parents=True,exist_ok=True)
  if (out/'metrics.json').exists():continue
  m=Predictor('whole_flow_'+arm,device=a.device);pred=np.lib.format.open_memmap(out/'predictions.npy',mode='w+',dtype='i2',shape=(len(d['y']),));start=time.monotonic()
  for lo in range(0,len(pred),32768):
   pred[lo:lo+32768]=m.predict(d['X'][lo:lo+32768],d['s'][lo:lo+32768])
   if lo%524288==0:print('REFERENCE',a.split,arm,lo,round(time.monotonic()-start,1),flush=True)
  pred.flush();result=dict(overall=metric(d['y'],pred),by_month={str(v):metric(d['y'][d['month']==v],pred[d['month']==v]) for v in np.unique(d['month'])},elapsed=time.monotonic()-start,device=a.device,fixed_model=True)
  dump(out/'metrics.json',result);print('REFERENCE_DONE',a.split,arm,100*result['overall']['macro_f1'],flush=True);del m
if __name__=='__main__':main()
