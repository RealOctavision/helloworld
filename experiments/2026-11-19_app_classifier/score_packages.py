"""Score the files actually shipped, not the uncompressed training instances."""
import json
from pathlib import Path
import torch
import numpy as np
from predict import AppClassifier,configure_cpu
from full_eval import summarize
from models import DATA,EXP,HERE
def run(names):
    configure_cpu();out=HERE/'full';out.mkdir(exist_ok=True)
    source=DATA/'test';x=np.load(source/'X.npy',mmap_mode='r');s=np.load(source/'s.npy',mmap_mode='r')
    base=np.load(EXP/'2026-11-18_report_followup/remote/fresh_results/always.npy',mmap_mode='r')
    y=np.load(source/'y.npy');day=np.load(source/'day.npy')
    for name in names:
        file=HERE/'deploy'/f'{name}.quicmodel';net=AppClassifier(file)
        target=np.lib.format.open_memmap(out/f'{name}.npy',mode='w+',dtype='u1',shape=(len(x),))
        for lo in range(0,len(x),8192):
            sl=slice(lo,lo+8192);target[sl]=net.predict(x[sl],s[sl])
            if lo%524288==0:print(name,lo,len(x),flush=True)
        target.flush()
        r=summarize(y,day,target,base);r.update(bytes=file.stat().st_size,parameters=net.meta['parameters'])
        (out/f'{name}_scores.json').write_text(json.dumps(r,indent=2));print(name,r['accuracy'],r['macro_f1'],flush=True)
if __name__=='__main__':
    import sys
    run(sys.argv[1:])
