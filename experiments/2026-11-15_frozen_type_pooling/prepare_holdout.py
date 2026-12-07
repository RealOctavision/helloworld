"""Read reserved months only after the frozen development screen passes."""
from pathlib import Path
import json, sys
import numpy as np
import tables

O=Path(__file__).resolve().parent; R=O.parents[1]
sys.path.insert(0,str(R/'experiments/2026-10-30_midterm_restart'))
from data import canonical, save_npz, digest, write_json
p=json.loads((O/'protocol.json').read_text())
screen=json.loads((O/'development_summary.json').read_text())
assert screen['advance_to_holdout'] and screen['protocol_sha256']==digest(O/'protocol.json')
for name,value in p['code_sha256'].items(): assert digest(O/name)==value
cfg=json.loads((R/'experiments/2026-10-30_midterm_restart/config.json').read_text())
co=cfg['cohorts']['google_included20']; codes=np.array(co['codes']); source=R/cfg['source']
assert digest(source)==cfg['source_sha256']
dest=O/'prepared'; dest.mkdir(exist_ok=True)
manifest={'source_sha256':cfg['source_sha256'],'classes':co['classes'],'artifacts':{},'months':{}}
with tables.open_file(source,'r') as f:
    for _,month in p['holdout']:
        acc={k:[] for k in ['X','qp','id','y','day']}
        for nd in sorted(f.root.flows._f_iter_nodes(),key=lambda n:n.name):
            if int(nd.name[1:7])!=month: continue
            apps=nd.col('APP'); ix=np.flatnonzero(np.isin(apps,codes)); row=nd.read_coordinates(ix)
            if not len(row): continue
            acc['X'].append(canonical(row['PPI']))
            acc['qp'].append(row['QUIC_PACKETS'].astype(np.uint8)); acc['id'].append(row['ID'])
            acc['day'].append((row['TIME_FIRST']//86400).astype(np.int32))
            lookup={int(c):i for i,c in enumerate(codes)}
            acc['y'].append(np.array([lookup[int(c)] for c in row['APP']],dtype=np.int64))
        z={k:np.concatenate(v) for k,v in acc.items()}
        assert len(np.unique(z['id']))==len(z['id'])
        valid=z['X'][:,1]!=0
        assert np.array_equal(valid,np.arange(30)[None,:]<valid.sum(1)[:,None])
        name=f'eval_{month}.npz';save_npz(dest/name,**z)
        manifest['artifacts'][name]=digest(dest/name)
        manifest['months'][str(month)]={'n':len(z['y']),'support':np.bincount(z['y'],minlength=20).tolist()}
        print('PREPARED',month,len(z['y']),flush=True)
write_json(dest/'manifest.json',manifest)
