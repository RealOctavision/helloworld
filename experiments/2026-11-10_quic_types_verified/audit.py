from pathlib import Path
import json, hashlib, collections, sys
import numpy as np
import tables

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
AUD=ROOT/'experiments/2026-10-28_data_audit'
OLD=ROOT/'experiments/2026-11-10_stage_feature_analysis'
man=json.loads((AUD/'manifest.json').read_text())
meta=np.load(AUD/'meta.npy',mmap_mode='r'); ppi=np.load(AUD/'ppi.npy',mmap_mode='r')
cfg=json.loads((ROOT/'experiments/2026-10-30_midterm_restart/config.json').read_text())
services=cfg['cohorts']['google_included20']['classes']; codes=[man['enum'][s] for s in services]
rng=np.random.default_rng(20261110)
selected=[]; labels=[]; splits=[]
for month in ['202501','202504']:
    for k,code in enumerate(codes):
        idx=np.flatnonzero((meta['month']==man['months'].index(month))&(meta['app']==code))
        pick=np.sort(rng.choice(idx,min(3000,len(idx)),replace=False))
        selected.extend(pick.tolist());labels.extend([k]*len(pick));splits.extend([month]*len(pick))
selected=np.array(selected); ids=np.asarray(meta['id'][selected]); order=np.argsort(ids)
sample_q=np.full((len(ids),30),-1,dtype='i2'); sample_z=np.zeros(len(ids),dtype='u2')
sample_p=np.asarray(ppi[selected]).copy(); sample_day=np.asarray(meta['day'][selected]).copy()

def first(mask):
    return np.where(mask.any(1),mask.argmax(1),-1)

def boundary_stats(x,q,z):
    d=x[:,:,1];s=x[:,:,2];a=d!=0; low=q&31;pos=np.arange(30)[None,:]
    fs=first(d<0); bs=first((d>0)&(s<200)&(pos>fs[:,None])&(fs[:,None]>=0))
    bh=first((d>0)&((q&4)!=0)&a)
    both=(bs>=0)&(bh>=0); co=(a&((low&(low-1))!=0)).any(1);zero=(a&((low&2)!=0)).any(1)
    partitions={'all':np.ones(len(x),bool),'no_0rtt_no_multi':~zero&~co,'zero_rtt_observed':zero,'multi_long_type':co,'zero_rtt_whole_flow':z>0}
    out={}
    for name,m in partitions.items():
        b=both&m; n=int(m.sum());diff=bs[b]-bh[b]
        out[name]={'n':n,'reference_found':int(((bh>=0)&m).sum()),'proxy_found':int(((bs>=0)&m).sum()),'both':int(b.sum()),'exact':int((diff==0).sum()),'within1':int((abs(diff)<=1).sum()),'proxy_without_reference':int(((bs>=0)&(bh<0)&m).sum()),'reference_without_proxy':int(((bs<0)&(bh>=0)&m).sum()),'neither':int(((bs<0)&(bh<0)&m).sum()),'handshake_after_first_client_H':int((m&(bh>=0)&(a&((q&4)!=0)&(pos>bh[:,None])).any(1)).sum()),'residual128_before_first_client_H':int((m&(bh>=0)&(a&(q==128)&(pos<bh[:,None])).any(1)).sum())}
    return out,bs,bh

audit={};by_service={};matched=0;sample_seen=np.zeros(len(ids),dtype=bool)
source=ROOT/man['source']
with tables.open_file(source,'r') as h:
    for month in ['202501','202504']:
        agg=collections.Counter();vals=collections.Counter(); bstore=[];qstore=[];zstore=[];ystore=[]
        mi=man['months'].index(month)
        for t in sorted(h.root.flows._f_iter_nodes(),key=lambda t:t.name):
            if not t.name[1:].startswith(month):continue
            rows=t.read();raw=rows['PPI'];active=raw[:,1,:]!=0;q=rows['QUIC_PACKETS'];a=agg
            a['rows']+=len(rows);a['valid_positions']+=int(active.sum());a['ppi_len_mismatch']+=int((active.sum(1)!=rows['PPI_LEN']).sum())
            a['type_zero_in_valid_ppi']+=int(((q==0)&active).sum());a['type_nonzero_in_padding']+=int(((q!=0)&~active).sum());a['unknown_bits']+=int((active&((q&~159)!=0)).sum())
            a['nontrailing_ppi']+=int((active&(np.cumsum(~active,axis=1)>0)).any(1).sum())
            vv,cc=np.unique(q[active],return_counts=True);vals.update({int(v):int(c) for v,c in zip(vv,cc)})
            day=int(t.name[1:]);ci=np.flatnonzero((meta['day']==day)&np.isin(meta['app'],codes))
            ri=np.argsort(rows['ID']); where=np.searchsorted(rows['ID'][ri],meta['id'][ci]); assert np.all(where<len(rows))
            rr=ri[where]; assert np.array_equal(rows['ID'][rr],meta['id'][ci]); assert np.array_equal(raw[rr].transpose(0,2,1),ppi[ci]);matched+=len(ci)
            x=raw[rr].transpose(0,2,1); bstore.append(x);qstore.append(q[rr]);zstore.append(rows['QUIC_ZERO_RTT'][rr]);ystore.append(rows['APP'][rr])
            so=np.searchsorted(ids[order],rows['ID']);present=(so<len(ids)); ok=np.flatnonzero(present);ok=ok[ids[order[so[ok]]]==rows['ID'][ok]];dest=order[so[ok]]
            assert not sample_seen[dest].any();assert np.array_equal(sample_p[dest],raw[ok].transpose(0,2,1))
            sample_q[dest]=q[ok];sample_z[dest]=rows['QUIC_ZERO_RTT'][ok];sample_seen[dest]=True
        x=np.concatenate(bstore);q=np.concatenate(qstore);z=np.concatenate(zstore);y=np.concatenate(ystore)
        bs,_,_=boundary_stats(x,q,z); audit[month]={'alignment':dict(agg),'values':dict(sorted(vals.items())),'mixed20_boundary':bs}
        by_service[month]={s:boundary_stats(x[y==c],q[y==c],z[y==c])[0]['all'] for s,c in zip(services,codes)}
        print(month,json.dumps(audit[month],ensure_ascii=False),flush=True)
assert sample_seen.all() and (sample_q>=0).all()
sys.path.insert(0,str(OLD));import stage_features as old
ntr=sum(m=='202501' for m in splits)
f,b=old.feats(sample_p)
saved=np.load(OLD/'stage_features_sample.npz')
assert np.array_equal(f[:ntr].astype('f4'),saved['Xtr']);assert np.array_equal(f[ntr:].astype('f4'),saved['Xte'])
assert np.array_equal(b[:ntr],saved['Btr']);assert np.array_equal(b[ntr:],saved['Bte'])
np.savez_compressed(HERE/'sample.npz',ppi=sample_p,q=sample_q,zero_rtt=sample_z,y=np.array(labels),split=np.array(splits),id=ids,day=sample_day,services=np.array(services),cache_indices=selected)
res={'source':man['source'],'source_sha256_preexisting':man['source_sha256'],'source_size_current':source.stat().st_size,'months':audit,'per_service_boundary':by_service,'cache_rows_exactly_matched':matched,'sample_rows':len(ids),'sample_train':ntr,'sample_test':len(ids)-ntr,'old_feature_array_reproduction':True,'reference':'first client datagram containing a recorded Handshake bit, not handshake completion','source_mapping_limit':'Exact deployed exporter commit and original CESNET pcaps unavailable; source-counter semantics plus structural and ID/cache equality checks, not packet-content ground truth.'}
(HERE/'audit.json').write_text(json.dumps(res,ensure_ascii=False,indent=2))
print('AUDIT COMPLETE',matched,len(ids),flush=True)
