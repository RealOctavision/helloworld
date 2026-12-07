"""Run extracted distributions without any project imports in the child process."""
import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile
import numpy as np
from data import HERE,CACHE,TEACHER,FlowSet,dump

def main():
    d=FlowSet('blind')
    rows=np.sort(np.random.default_rng(241153).choice(len(d.y),2048,replace=False))
    source=dict(zip(('X','s','header','events','tls_type'),d.batch(rows)))
    inp=CACHE/'release_check.npz'
    np.savez_compressed(inp,**source)
    report={}
    for kind in ['teacher','hybrid','students','single_student']:
        path=HERE/'release'/f'QUIC_{kind}.zip'
        root=CACHE/('unpacked_'+kind)
        with zipfile.ZipFile(path) as f:f.extractall(root)
        if kind in ('students','single_student'):
            runs=[(f.stem,['serve.py',f.name]) for f in sorted(root.glob('*.quicmodel'))]
        else:runs=[(kind,['ranked.py'])]
        for name,cmd in runs:
            out=root/f'{name}_out.npy'
            subprocess.run([sys.executable,*cmd,str(inp),'--output',str(out)],cwd=root,check=True)
            p=np.load(out)
            if name=='teacher':ref=np.load(TEACHER/'blind_pred.npy',mmap_mode='r')[rows]
            elif name=='hybrid':
                from hybrid import Hybrid
                model=Hybrid();ref=model.predict(*source.values(),batch_size=512)
            else:
                from serve import Classifier
                ref=Classifier(HERE/f'{name}.quicmodel').predict(*source.values())
            matches=int(np.sum(p==ref))
            report[kind+'/'+name]=dict(matched=matches,rows=len(p),zip_bytes=path.stat().st_size)
            assert matches==len(rows),(name,matches)
            print('standalone',name,matches,flush=True)
    dump(HERE/'release_verification.json',report)
if __name__=='__main__':
    from serve import configure
    configure(2)
    main()
