"""Exhaustive local XS scan. Read-only source; no fitting, network or identifiers beyond source ID.
Run with data/.venv Python (PyTables). Feature matrix indexes the audited raw cache.
"""
from pathlib import Path
import hashlib, json, time
import numpy as np
import tables

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
AUDIT=ROOT/'experiments/2026-10-28_data_audit'
SOURCE=ROOT/'research/2026-09-22_plan_support/data/CESNET-QUICEXT-25-XS.h5'
NAMES=['ppi_length','ppi_duration_s','size_mean','size_std','size_forward_mean','size_reverse_mean',
       'reverse_packet_fraction','reverse_byte_fraction','direction_changes','max_direction_run',
       'zero_ipt_fraction','mean_log1p_ipt','ipt_max_ms','small_size_fraction','large_size_fraction',
       'size1200_fraction','first_size','first_reverse_size','first_reverse_delay_s',
       'size_clip_fraction','ipt_clip_fraction','full_packets','full_bytes','full_duration_s',
       'full_reverse_packet_fraction','full_reverse_byte_fraction','observed_packet_fraction',
       'observed_time_fraction','has_unobserved_packets','early_size_mean','late_size_mean',
       'early_reverse_fraction','late_reverse_fraction','zero_rtt_present','multiplexed_present']
HISTS=['PHIST_SRC_SIZES','PHIST_DST_SIZES','PHIST_SRC_IPT','PHIST_DST_IPT']
NAMES += [f'{h}_fraction_{b}'for h in HISTS for b in range(8)]

def dump(path,obj):path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def digest(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()

def features(r):
    x=r['PPI'].astype('float64');ipt,dr,sz=x[:,0],x[:,1],x[:,2]
    m=dr!=0;n=m.sum(1);fw=dr==1;rv=dr==-1
    safe=lambda a,b:np.divide(a,b,out=np.zeros_like(a,dtype=float),where=b!=0)
    total=r['PACKETS'].astype(float)+r['PACKETS_REV'];bt=r['BYTES'].astype(float)+r['BYTES_REV']
    first=np.argmax(rv,axis=1);has=rv.any(1);ar=np.arange(len(r))
    run=np.zeros(len(r));mx=np.zeros(len(r))
    for k in range(30):
        run=np.where(m[:,k],np.where((k>0)&(dr[:,k]==dr[:,max(k-1,0)]),run+1,1),0)
        mx=np.maximum(mx,run)
    mn=safe(sz.sum(1),n);std=np.sqrt(np.maximum(safe((sz*sz).sum(1),n)-mn*mn,0))
    cols=[n,ipt.sum(1)/1000,mn,std,safe((sz*fw).sum(1),fw.sum(1)),safe((sz*rv).sum(1),rv.sum(1)),
          safe(rv.sum(1),n),safe((sz*rv).sum(1),sz.sum(1)),((dr[:,1:]!=dr[:,:-1])&m[:,1:]&m[:,:-1]).sum(1),mx,
          safe(((ipt[:,1:]==0)&m[:,1:]).sum(1),np.maximum(n-1,0)),safe((np.log1p(ipt)*m).sum(1),n),ipt.max(1),
          safe(((sz<=128)&m).sum(1),n),safe(((sz>=1024)&m).sum(1),n),safe(((sz==1200)&m).sum(1),n),
          sz[:,0],np.where(has,sz[ar,first],0),np.where(has,np.cumsum(ipt,axis=1)[ar,first]/1000,0),
          safe(((sz>1500)&m).sum(1),n),safe(((ipt>65000)&m).sum(1),n),
          total,bt,r['DURATION'],safe(r['PACKETS_REV'].astype(float),total),safe(r['BYTES_REV'].astype(float),bt),
          safe(n,total),safe(r['PPI_DURATION'].astype(float),r['DURATION']),total>n,
          safe(sz[:,:10].sum(1),m[:,:10].sum(1)),safe(sz[:,20:].sum(1),m[:,20:].sum(1)),
          safe(rv[:,:10].sum(1),m[:,:10].sum(1)),safe(rv[:,20:].sum(1),m[:,20:].sum(1)),
          r['QUIC_ZERO_RTT']>0,r['QUIC_MULTIPLEXED']>0]
    for h in HISTS:
        z=r[h].astype(float);cols.extend(safe(z[:,b],z.sum(1))for b in range(8))
    return np.column_stack(cols).astype('f4')

def main():
    t0=time.perf_counter();a=json.loads((AUDIT/'manifest.json').read_text())
    cfg=json.loads((ROOT/'experiments/2026-10-30_midterm_restart/config.json').read_text())
    codes=sorted({c for v in cfg['cohorts'].values()for c in v['codes']})
    names={c:s for v in cfg['cohorts'].values()for c,s in zip(v['codes'],v['classes'])}
    assert len(codes)==33
    meta=np.load(AUDIT/'meta.npy',mmap_mode='r')[:a['selected_valid_rows']]
    ppi=np.load(AUDIT/'ppi.npy',mmap_mode='r')[:len(meta)]
    idx=np.flatnonzero(np.isin(meta['app'],codes));mm=meta[idx]
    np.save(HERE/'cache_rows.npy',idx);np.save(HERE/'meta.npy',mm)
    f=np.lib.format.open_memmap(HERE/'features.npy',mode='w+',dtype='f4',shape=(len(idx),len(NAMES)))
    order=np.argsort(mm['id']);sorted_ids=mm['id'][order]
    assert np.all(sorted_ids[1:]>sorted_ids[:-1])
    seen=np.zeros(len(mm),bool);scanned=0;packet_slots=0;maxpacket=0;row_counts={}
    source_sha=digest(SOURCE);assert source_sha==a['source_sha256']
    with tables.open_file(SOURCE,'r')as h:
        nodes=sorted(h.root.flows._f_iter_nodes(),key=lambda n:n.name)
        for j,node in enumerate(nodes):
            r=node.read();scanned+=len(r)
            pos=np.searchsorted(sorted_ids,r['ID']);safe=np.minimum(pos,len(sorted_ids)-1)
            ok=(pos<len(sorted_ids))&(sorted_ids[safe]==r['ID']);ii=order[pos[ok]];r=r[ok]
            assert not seen[ii].any()
            assert np.array_equal(r['PPI'],ppi[idx[ii]].transpose(0,2,1))
            z=features(r);assert z.shape==(len(r),len(NAMES)) and np.isfinite(z).all()
            assert np.all(z[:,21]>=z[:,0])
            f[ii]=z;seen[ii]=True;packet_slots+=int(z[:,0].sum());maxpacket=max(maxpacket,int(z[:,21].max(initial=0)))
            if j%45==0 or j==len(nodes)-1:
                msg=dict(stage='source_scan',days=j+1,rows_scanned=scanned,selected=int(seen.sum()),seconds=round(time.perf_counter()-t0,1))
                print(json.dumps(msg),flush=True);dump(HERE/'status.json',msg)
    assert seen.all() and scanned==10_000_000
    f.flush()
    for mo in range(12):
        row_counts[a['months'][mo]]={names[c]:int(((mm['month']==mo)&(mm['app']==c)).sum())for c in codes}
    manifest=dict(completed=True,source=str(SOURCE.relative_to(ROOT)),source_sha256=source_sha,source_rows=scanned,
        selected_flows=len(mm),stored_valid_packets=packet_slots,services=names,cohorts=cfg['cohorts'],months=a['months'],
        features=NAMES,histogram_fields=HISTS,monthly_support=row_counts,elapsed_seconds=time.perf_counter()-t0,
        semantics='All local XS rows for the union of33 final services. Raw distributions include repeats; evaluation separately excludes target training/development overlap.',
        limitation='Only first30 ordered packets stored. Later packets represented by full exported-flow counters/histograms, not full sequences or complete application sessions.',
        fractions='Rates average per flow unless explicitly packet-weighted. Zero denominator yields0; first_reverse fields0 means absent; late features0 may mean fewer than21 packets.',
        source_cache_ppi_full_match=True,feature_dtype='float32 descriptive derived features; native original HDF5 preserved',
        references=['https://cesnet.github.io/cesnet-datazoo/features/'])
    dump(HERE/'manifest.json',manifest);dump(HERE/'status.json',dict(stage='extraction_completed',selected_flows=len(mm),seconds=manifest['elapsed_seconds']))
    print(json.dumps(dict(done=True,flows=len(mm),packets=packet_slots,seconds=manifest['elapsed_seconds'])),flush=True)

if __name__=='__main__':main()
