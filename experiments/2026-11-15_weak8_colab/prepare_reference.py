"""Reconstruct the already-inspected original natural-frequency reference.

This is not the newly reserved confirmation set; no predictions or fitting.
"""
from pathlib import Path
import numpy as np,tables,json,time,hashlib
from prepare import read,split,saveparts
H=Path(__file__).resolve().parent
def main():
    dest=H/'data/reference'
    if (dest/'manifest.json').exists():return
    start=time.monotonic();ids=[]
    with tables.open_file(H/'XS.h5') as h:
        for node in h.root.flows._f_iter_nodes():ids.append(node.col('ID'))
    ids=np.sort(np.concatenate(ids));parts=H/'data/reference_parts';parts.mkdir(exist_ok=True);paths=[]
    with tables.open_file(H/'M.h5') as h:
        for j,node in enumerate(sorted(h.root.flows._f_iter_nodes(),key=lambda n:n.name)):
            d=read(node);pos=np.searchsorted(ids,d['id']);seen=(pos<len(ids))&(ids[np.minimum(pos,len(ids)-1)]==d['id'])
            keep=(split(d['gh'])==3)&~seen
            if keep.any():
                path=parts/f'{j}.npz';np.savez(path,**{k:v[keep] for k,v in d.items()});paths.append((path,int(keep.sum())))
            if j%60==0:print('REFERENCE_PREPARE',j,round(time.monotonic()-start,1),flush=True)
    saveparts(dest,paths,'Already examined original M confirmation: hash3, excluding XS source IDs; now exploratory reference');parts.rmdir()
    expected=json.loads((H/'reference_expected.json').read_text())
    for k,h in expected['sha256'].items():assert hashlib.file_digest((dest/f'{k}.npy').open('rb'),'sha256').hexdigest()==h,(k,'original reference identity mismatch')
    print('REFERENCE_EXACT_ROWS_VERIFIED',len(np.load(dest/'y.npy')),round(time.monotonic()-start,1),flush=True)
if __name__=='__main__':main()
