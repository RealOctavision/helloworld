"""Rebuild the exact historic Q1 curation, then increase the cap within class/month."""
from pathlib import Path
import importlib.util
import json
import os
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
OUT=HERE/'extended'
BASE=ROOT/'experiments/2026-11-02_overnight_scaling/retry_20261102'
SRC=ROOT/'side_experiments/2026-11-05_mixed_nongoogle_transfer/mixed20'
VAL=SRC/'validation.npz'
SEEDS=(301,302)
SOURCE=ROOT/'research/2026-09-22_plan_support/data/CESNET-QUICEXT-25-XS.h5'
AUDIT=ROOT/'experiments/2026-10-28_data_audit'
spec=importlib.util.spec_from_file_location('teacher_q1_canonical',ROOT/'experiments/2026-10-30_midterm_restart/data.py')
d=importlib.util.module_from_spec(spec);spec.loader.exec_module(d)
def read(path):return json.loads(path.read_text())
OLD=read(SRC/'data.json')
CAP=10000


def main():
    python=ROOT/'research/2026-09-22_plan_support/data/.venv/bin/python'
    if Path(sys.prefix)!=python.parent.parent:
        os.execv(python,[str(python),str(Path(__file__).resolve())])
    import tables
    OUT.mkdir(exist_ok=True)
    inputs=dict(protocol=d.digest(HERE/'EXTENDED_PROTOCOL.md'),data_script=d.digest(Path(__file__)),
                source_sha256=d.digest(SOURCE),canonical_script=d.digest(Path(d.__file__)),old_data=d.digest(SRC/'data.json'),
                audit=d.digest(AUDIT/'manifest.json'))
    assert inputs['source_sha256']==OLD['source_sha256']
    design=OUT/'pool_design.json'
    if design.exists():assert read(design)==inputs
    else:d.write_json(design,inputs)
    if (OUT/'pool_lock.json').exists():
        z=read(OUT/'pool_lock.json');assert z['design']==d.digest(OUT/'pool_design.json')
        for s in SEEDS:assert d.digest(OUT/f'fit_{s}.npz')==z['fits'][str(s)]['sha256']
        return
    exclusions=[]
    for month in (202501,202504,202505):
        exclusions.append(ROOT/f'experiments/2026-11-01_student_improvements/evaluation_inputs/google_included20_{month}.npz')
    exclusions.append(BASE/'inputs/google_included20_validation.npz')
    exclusions.append(VAL)
    refs=[]; rowid=[]
    for p in exclusions:
        with np.load(p) as z:
            refs.append(d.exact_keys(z['X']));rowid.append(z['id'])
    refuse=np.unique(np.concatenate(refs)); forbidden_id=np.unique(np.concatenate(rowid));del refs,rowid
    audit=read(AUDIT/'manifest.json')
    ar=np.load(AUDIT/'meta.npy',mmap_mode='r')[:audit['selected_valid_rows']]
    cache=np.load(AUDIT/'ppi.npy',mmap_mode='r')
    target=np.flatnonzero((ar['day']>=20250101)&(ar['day']<=20250331)&np.isin(ar['app'],OLD['codes']))
    code=np.full(256,-1,'i8');code[OLD['codes']]=np.arange(20)
    fields=('id','y','X','day','time_first','time_last')
    acc={name:[] for name in fields}
    with tables.open_file(SOURCE,'r') as h:
        for day in np.unique(ar['day'][target]):
            pos=target[ar['day'][target]==day]
            node=getattr(h.root.flows,'D'+str(day))
            node_ids=node.col('ID'); order=np.argsort(node_ids);ix=order[np.searchsorted(node_ids[order],ar['id'][pos])]
            assert np.array_equal(node_ids[ix],ar['id'][pos])
            start=node.col('TIME_FIRST')[ix];end=node.col('TIME_LAST')[ix]
            keep=(start>=1735689600)&(end<1742860800)
            ix=ix[keep];pos=pos[keep]
            if not len(ix):continue
            x=d.canonical(cache[pos].transpose(0,2,1))
            np.testing.assert_array_equal(x,d.canonical(node.read_coordinates(ix,field='PPI')))
            np.testing.assert_array_equal(ar['app'][pos],node.read_coordinates(ix,field='APP'))
            ids=ar['id'][pos].astype('i8')
            keys=d.exact_keys(x)
            check=np.searchsorted(refuse,keys); hit=(check<len(refuse))&(refuse[np.minimum(check,len(refuse)-1)]==keys)
            clean=~hit&~np.isin(ids,forbidden_id)
            for k,a in zip(fields,(ids,code[ar['app'][pos]],x,np.full(len(x),day,'i4'),start[keep],end[keep])):
                acc[k].append(a[clean])
    data={k:np.concatenate(parts) for k,parts in acc.items()};del acc,refuse
    keep,detail,curation=d.curate(data['X'],data['y'],data['id'])
    del detail
    assert curation==OLD['curation'],(curation,OLD['curation'])
    data={k:v[keep] for k,v in data.items()}
    order=np.argsort(data['id']);months=data['day']//100;fits={}
    for seed in SEEDS:
        with np.load(SRC/f'fit_{seed}.npz') as z:
            old_ids=z['id'];orig=order[np.searchsorted(data['id'][order],old_ids)]
            for k in fields:np.testing.assert_array_equal(data[k][orig],z[k])
        used=np.zeros(len(months),dtype=bool);used[orig]=True
        rng=np.random.default_rng(seed+22044);extra=[]
        counts=[]
        for ym in (202501,202502,202503):
            for cls in range(20):
                mask=(data['y']==cls)&(months==ym)
                old=int(np.count_nonzero(mask&used))
                candidate=np.flatnonzero(mask&~used)
                more=rng.permutation(candidate)[:max(0,CAP-old)]
                extra.append(more)
                counts.append(dict(ym=ym,cls=cls,old=old,new=len(more),eligible=int(mask.sum())))
        ix=np.concatenate([orig,*extra])
        assert len(np.unique(data['id'][ix]))==len(ix)
        path=OUT/f'fit_{seed}.npz'
        d.save_npz(path,**{k:v[ix] for k,v in data.items()})
        fits[str(seed)]=dict(n=len(ix),old_n=len(orig),new_n=len(ix)-len(orig),counts=counts,sha256=d.digest(path),
                             first=float(data['time_first'][ix].min()),last=float(data['time_last'][ix].max()))
        print('expanded Q1',seed,len(orig),len(ix),flush=True)
    d.write_json(OUT/'pool_lock.json',dict(design=d.digest(OUT/'pool_design.json'),curation=curation,fits=fits,
          exclusion={str(p.relative_to(ROOT)):d.digest(p) for p in exclusions}))


if __name__=='__main__':main()
