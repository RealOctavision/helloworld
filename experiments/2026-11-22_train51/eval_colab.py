"""Evaluate the two remote seeds on public inputs. Export predictions and metrics only."""
import gzip
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parent
TOP=ROOT.parent
RECIPE=TOP/'2026-11-21_widehead_final'
OLD=TOP/'2026-11-19_ads_drift/cache'
os.environ['PACKS']='/content'
os.environ['MERGED51_INPUT']=str(RECIPE/'data')
os.environ['MERGED51_TREE_DEVICE']='cuda'
sys.path.insert(0,str(RECIPE))

def wait(path):
    while not path.exists():time.sleep(3)

def public_inputs():
    import runner
    file=Path('/content/extra51_ready.json')
    wait(file)
    for name,digest in json.loads(file.read_text()).items():
        assert Path(name).name==name and hashlib.file_digest((Path('/content')/name).open('rb'),'sha256').hexdigest()==digest
    for part in ('selection','test'):
        runner.unpack(part)
    src=TOP/'2026-11-18_final_headtohead'
    if not src.exists():src.symlink_to(RECIPE/'data',target_is_directory=True)
    OLD.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile('/content/extra51_splits.zip') as z:
        assert set(z.namelist())=={'train/ix.npy','trainplus/ix.npy','valid/ix.npy','test/ix.npy','spare/cohort_ready.json'}
        z.extractall(OLD)
    for part in ('train','trainplus','valid','test'):
        ix=np.load(OLD/part/'ix.npy',mmap_mode='r')
        raw='test' if part=='test' else 'selection'
        y=np.load(src/raw/'y.npy',mmap_mode='r')[ix]
        np.save(OLD/part/'y.npy',y)
    for part,n in [('spare',338001),('blind',556687)]:
        dst=OLD/part;dst.mkdir(exist_ok=True)
        arrays={}
        cursor=0
        for path in sorted(Path('/content').glob(f'extra51_{part}_*.npz')):
            assert int(path.stem.split('_')[-1])==cursor
            with np.load(path) as f:
                size=f['size'];x=np.stack((f['ipt'],np.sign(size),np.abs(size)),axis=1).astype('f4')
                for key,v in [('X',x),('s',f['s']),('y',f['y'])]:
                    if key not in arrays:
                        arrays[key]=np.lib.format.open_memmap(dst/(key+'.npy'),mode='w+',dtype=v.dtype,shape=(n,*v.shape[1:]))
                    arrays[key][cursor:cursor+len(v)]=v
                cursor+=len(x)
        assert cursor==n
        for arr in arrays.values():arr.flush()

def cmd(*args):
    subprocess.run([sys.executable,'-u',*args],cwd=ROOT,check=True)

def export_margins():
    # These are per-flow outputs for the public evaluation/development sets only.
    # The trained tree is never serialized into these files.
    for part in ('calibration','selection','spare','test','blind'):
        path=ROOT/'tree_cache'/(part+'.npy')
        scores=np.load(path,mmap_mode='r')
        assert scores.ndim==2 and scores.shape[1]==51 and scores.dtype==np.float32
        prefix='m51_scores_'+part
        pieces=[]
        with path.open('rb') as f:
            digest=hashlib.sha256()
            while block:=f.read(10*1024*1024):
                digest.update(block)
                compressed=gzip.compress(block,compresslevel=1)
                name=f'{prefix}_{len(pieces):03d}.gz'
                (Path('/content')/name).write_bytes(compressed)
                pieces.append([name,hashlib.sha256(compressed).hexdigest()])
        manifest=dict(pieces=pieces,sha256=digest.hexdigest(),shape=scores.shape)
        (Path('/content')/(prefix+'.json')).write_text(json.dumps(manifest))
        print('Score output available',part,len(scores),flush=True)

def main():
    public_inputs()
    # The original experts discover their data by locating an experiments ancestor.
    layout=TOP/'experiments'
    layout.mkdir(exist_ok=True)
    original='2026-11-22_widehead_macro95'
    (layout/original).mkdir(exist_ok=True)
    for name in ('train.py','reference.py'):
        shutil.copyfile(TOP/original/name,layout/original/name)
    for name in ('2026-11-18_final_headtohead','2026-11-21_final_recipe_cohorts'):
        if not (layout/name).exists():(layout/name).symlink_to(TOP/name,target_is_directory=True)
    os.environ['MERGED51_EXPERIMENTS']=str(layout)
    cmd('rank51.py','build')
    wait(ROOT/'tree.json')
    cmd('score51.py','tree')
    export_margins()
    for seed in ('816','817'):
        wait(ROOT/seed/'joint.json')
        cmd('score51.py','seed','--device','cuda','--seed',seed)
        cmd('rank51.py','fit','--seed',seed)
        with zipfile.ZipFile(Path('/content')/('m51_evaluated_'+seed+'.tmp'),'w',zipfile.ZIP_DEFLATED) as z:
            for f in ('base.json','joint.json','training.json','reference_fit.json','test.json','blind.json','test_pred.npy','blind_pred.npy'):
                z.write(ROOT/seed/f,f)
        (Path('/content')/('m51_evaluated_'+seed+'.tmp')).replace(Path('/content')/('m51_evaluated_'+seed+'.zip'))
        print('Ready predictions and metrics',seed,flush=True)
    print('ALL_EVALUATED',flush=True)

if __name__=='__main__':main()
