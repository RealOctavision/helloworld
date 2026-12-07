"""Evaluate immutable earlier models; no fitting or candidate selection."""
from pathlib import Path
import sys,argparse,json,zipfile,time,hashlib
H=Path(__file__).resolve().parent
if not (H/'model_bundle/manifest.json').exists():
    spec=json.loads((H/'legacy_parts.json').read_text())
    with (H/'legacy.zip').open('wb') as f:
        for name in spec['names']:f.write((H/name).read_bytes())
    assert hashlib.file_digest((H/'legacy.zip').open('rb'),'sha256').hexdigest()==spec['sha256']
    with zipfile.ZipFile(H/'legacy.zip') as z:z.extractall(H)
sys.path.insert(0,str(H/'model_bundle'))
import numpy as np
from inference_api import Predictor
from core import setup,metric,dump
def main():
    p=argparse.ArgumentParser();p.add_argument('split',choices=['selection','confirmation','natural_confirmation']);a=p.parse_args();setup(2)
    if a.split!='selection':assert (H/'frozen.json').exists()
    d={k:np.load(H/'data'/a.split/f'{k}.npy',mmap_mode='r') for k in ['X','s','y','month']}
    for budget in ['first30','whole_flow']:
        for arm in ['no_ipt','with_ipt']:
            name=budget+'_'+arm;out=H/'legacy'/a.split/name;out.mkdir(exist_ok=True,parents=True)
            if (out/'metrics.json').exists():continue
            m=Predictor(name,device='cuda');start=time.monotonic();p=np.lib.format.open_memmap(out/'predictions.npy',mode='w+',dtype='i2',shape=(len(d['y']),))
            for lo in range(0,len(p),32768):
                p[lo:lo+32768]=m.predict(d['X'][lo:lo+32768],d['s'][lo:lo+32768])
                if lo%1048576==0:print('LEGACY',a.split,name,lo,round(time.monotonic()-start,1),flush=True)
            p.flush();r=dict(overall=metric(d['y'],p),by_month={str(v):metric(d['y'][d['month']==v],p[d['month']==v]) for v in np.unique(d['month'])},fixed_model=True,elapsed=time.monotonic()-start)
            dump(out/'metrics.json',r);print('LEGACY_DONE',a.split,name,r['overall']['macro_f1']*100,flush=True);del m
if __name__=='__main__':main()
