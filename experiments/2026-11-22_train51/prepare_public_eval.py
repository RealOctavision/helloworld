"""Package numerical inputs and split row offsets only for scoring the public benchmarks."""
import json
import math
import zipfile
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
OLD=ROOT.parent/'2026-11-19_ads_drift/cache'
STAGE=Path('/private/tmp/capstone_merged51_eval')
def prepare():
    STAGE.mkdir(exist_ok=True)
    for part in ('spare','blind'):
        src=OLD/part
        x,s,y=(np.load(src/(k+'.npy'),mmap_mode='r') for k in ('X','s','y'))
        for i in range(0,len(y),60000):
            sl=slice(i,i+60000)
            np.savez_compressed(STAGE/f'extra51_{part}_{i:08d}.npz',
                                size=(x[sl,1]*x[sl,2]).astype('i2'),ipt=x[sl,0].astype('u2'),
                                s=s[sl],y=y[sl])
    with zipfile.ZipFile(STAGE/'extra51_splits.zip','w',zipfile.ZIP_DEFLATED) as z:
        for part in ('train','trainplus','valid','test'):
            z.write(OLD/part/'ix.npy',part+'/ix.npy')
        meta=json.loads((OLD/'spare/cohort_ready.json').read_text())
        z.writestr('spare/cohort_ready.json',json.dumps({k:meta[k] for k in ('support','all_eligible')}))
if __name__=='__main__':prepare()
