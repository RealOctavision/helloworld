"""Separate full-flow observation track, aligned by immutable source row IDs.

Extract only counters/histograms/duration. Never extract endpoint, SNI, TLS,
connection IDs, content, or app metadata. These are not first30 statistics.
"""
from pathlib import Path
import numpy as np,json,time,tables
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
M=ROOT/'side_experiments/2026-11-06_overnight53/data/source/CESNET-QUICEXT-25-M.h5'
XS=ROOT/'research/2026-09-22_plan_support/data/CESNET-QUICEXT-25-XS.h5'
FIELDS=['BYTES','BYTES_REV','PACKETS','PACKETS_REV','PHIST_SRC_SIZES','PHIST_DST_SIZES','DURATION','PHIST_SRC_IPT','PHIST_DST_IPT']

def extract(source,folders):
    targets=[];started=time.monotonic()
    for folder in folders:
        d=HERE/folder;ids=np.load(d/'id.npy');order=np.argsort(ids);sorted_ids=ids[order]
        assert len(np.unique(ids))==len(ids)
        path=d/'flowstats37.npy'
        if path.exists():
            a=np.lib.format.open_memmap(path,mode='r+');assert a.shape==(len(ids),37)
            seen=np.isfinite(a).all(1)
        else:
            a=np.lib.format.open_memmap(path,mode='w+',dtype='f4',shape=(len(ids),37));a[:]=np.nan
            seen=np.zeros(len(ids),bool)
        targets.append((folder,sorted_ids,order,a,seen))
    with tables.open_file(source) as h:
        for j,node in enumerate(sorted(h.root.flows._f_iter_nodes(),key=lambda n:n.name)):
            ids=node.col('ID').astype('i8');lookups=[]
            for folder,sorted_ids,order,a,seen in targets:
                pos=np.searchsorted(sorted_ids,ids);keep=(pos<len(sorted_ids))&(sorted_ids[np.minimum(pos,len(sorted_ids)-1)]==ids)
                ix=np.flatnonzero(keep);dest=order[pos[ix]];missing=~seen[dest]
                lookups.append((ix[missing],dest[missing]))
            if any(len(ix) for ix,_ in lookups):
                # One physical table read avoids decompressing each row group
                # nine times. Only the named statistics enter extracted arrays;
                # other source fields are neither inspected, printed nor saved.
                records=node.read();columns=[]
                for field in FIELDS:
                    v=records[field].astype('f4');columns.append(v[:,None] if v.ndim==1 else v)
                features=np.concatenate(columns,axis=1);assert features.shape[1]==37
                del records,columns
                assert np.isfinite(features).all() and (features>=0).all()
                for (_,_,_,a,seen),(ix,dest) in zip(targets,lookups):
                    assert not seen[dest].any();a[dest]=features[ix];seen[dest]=True
            if j%60==0:print('FULLFLOW',source.name,j,[(f,int(s.sum())) for f,_,_,_,s in targets],round(time.monotonic()-started,1),flush=True)
    for folder,_,_,a,seen in targets:
        a.flush();assert seen.all(),(folder,int((~seen).sum()))
        meta=dict(rows=len(a),columns=FIELDS,flat_columns=37,no_time_columns=list(range(20)),
            time_columns=list(range(20,37)),scope='entire exported flow, not first30',
            source=source.name,for_reporting_only='all original row IDs and partitions unchanged',
            excluded='IP, subnet, ASN, country, ports, SNI, user agent, connection IDs, TLS extensions, payload')
        (HERE/folder/'flowstats_manifest.json').write_text(json.dumps(meta,indent=2)+'\n')
    print('FULLFLOW_READY',source.name,round(time.monotonic()-started,1),flush=True)

if __name__=='__main__':
    extract(M,['large','confirmation'])
    extract(XS,['data'])
