"""Independent raw-source check of the new sampled pool."""
from pathlib import Path
import numpy as np,tables,json,zlib
O=Path(__file__).resolve().parent;ROOT=O.parents[2];p=np.load(O.parent/'pool.npz');X=p['X'];CAT=p['CAT'];ids=p['id'];y=p['y'];month=p['month'];day=p['day'];cols=p['cols'].tolist();ci={s:i for i,s in enumerate(cols)};order=np.argsort(ids);sid=ids[order];seen=np.zeros(len(ids),np.uint8)
cfg=json.loads((ROOT/'experiments/2026-10-30_midterm_restart/config.json').read_text());codes=np.array(cfg['cohorts']['google_included20']['codes']);counts={};cap_counts={};sha=None
numeric=['PPI_LEN','PPI_ROUNDTRIPS','PPI_DURATION','QUIC_TOKEN_LENGTH','QUIC_ZERO_RTT','QUIC_MULTIPLEXED','BYTES','BYTES_REV','PACKETS','PACKETS_REV','DURATION','FLOW_ENDREASON_IDLE','FLOW_ENDREASON_ACTIVE','FLOW_ENDREASON_OTHER']
with tables.open_file(ROOT/cfg['source'],'r') as h:
 for t in sorted(h.root.flows._f_iter_nodes(),key=lambda n:n.name):
  mo=int(t.name[1:7])
  if mo not in [202501,202502,202503,202504]:continue
  a=t.read();pos=np.searchsorted(sid,a['ID']);m=(pos<len(sid))&(sid[np.minimum(pos,len(sid)-1)]==a['ID']);ii=order[pos[m]];a0=a;a=a[m];seen[ii]+=1
  assert np.array_equal(y[ii],np.array([np.flatnonzero(codes==code)[0] for code in a['APP']]))
  assert (month[ii]==mo).all();assert np.array_equal(day[ii],(a['TIME_FIRST']//86400).astype(np.int32))
  assert np.array_equal(X[ii,:30],a['PPI'][:,0]);assert np.array_equal(X[ii,30:60],a['PPI'][:,1]*a['PPI'][:,2]);assert np.array_equal(X[ii,60:90],a['QUIC_PACKETS'])
  for key in numeric:assert np.array_equal(X[ii,ci[key]],a[key].astype(np.float32)),key
  for field,key in [('QUIC_OCCID','len_occid'),('QUIC_OSCID','len_oscid'),('QUIC_SCID','len_scid'),('QUIC_RETRY_SCID','len_retry_scid')]:assert np.array_equal(X[ii,ci[key]],np.char.str_len(a[field])),key
  for field,prefix in [('PHIST_SRC_SIZES','ph_src_size'),('PHIST_DST_SIZES','ph_dst_size'),('PHIST_SRC_IPT','ph_src_ipt'),('PHIST_DST_IPT','ph_dst_ipt'),('QUIC_TLS_EXT_TYPE','tls_type'),('QUIC_TLS_EXT_LEN','tls_len')]:
   b=ci[prefix+'0'];assert np.array_equal(X[ii,b:b+a[field].shape[1]],a[field].astype(np.float32)),field
  for j,field in enumerate(['QUIC_VERSION','QUIC_CLIENT_VERSION','QUIC_USER_AGENT','DST_ASN','DST_IP_SUBNET','DST_COUNTRY','QUIC_SNI']):
   want=a[field].astype(np.int64) if field in ['QUIC_VERSION','QUIC_CLIENT_VERSION','DST_ASN'] else np.array([zlib.crc32(s) for s in a[field]],np.int64)
   assert np.array_equal(CAT[ii,j],want),field
  cc=np.array([(a0['APP']==code).sum() for code in codes]);counts.setdefault(str(mo),np.zeros(20,np.int64));counts[str(mo)]+=cc
  if mo!=202504:
   want=np.minimum(cc,280);actual=np.bincount(y[ii],minlength=20);assert np.array_equal(actual,want)
assert (seen==1).all()
out={'source_rows_each_id_exactly_one':True,'all_numeric_and_categorical_features_match_source':True,'month_day_label_match_source':True,'daily_class_cap_280_verified':True,'source_mixed20_count':{m:int(c.sum()) for m,c in counts.items()},'pool_count':{str(m):int((month==m).sum()) for m in np.unique(month)}}
(O/'source_integrity.json').write_text(json.dumps(out,indent=2)+'\n');print(out)
