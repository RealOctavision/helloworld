"""Assess actual HTTP/3 endpoint labels during logged activities without handing those labels to the model."""
from collections import Counter,defaultdict
from pathlib import Path
import json,sys,zlib
import numpy as np
from archive import HERE,WORK,digest,write
sys.path.insert(0,str(HERE.parent))
import extract_mingled as ext
from extract_mingled import parser as quic

def decode(key,record):
    parts=key.split(',')
    seq=record['packet_data']
    if len(parts)!=5 or parts[-1].strip()!='17':return 'other_transport',None
    src,dst,tm,sizes,payload,flags=(seq[f] for f in ('src_port','dst_port','timestamp','L4_payload_bytes','L4_raw_payload','packet_dir'))
    if not len(src) or not all(len(a)==len(src) for a in (dst,tm,sizes,payload,flags)):return 'missing_sequence',None
    if 443 not in (src[0],dst[0]):return 'other_udp_port',None
    if dst[0]!=443 or src[0]==443:return 'first_not_client_datagram',None
    cli=src[0]
    direc=np.where((np.array(src)==cli)&(np.array(dst)==443),1,
                   np.where((np.array(src)==443)&(np.array(dst)==cli),-1,0))
    if np.any(direc==0):return 'port_tuple_changes',None
    code=np.asarray(flags)
    if np.any(~np.isin(code,[0,1])) or not np.all((code==code[0])==(direc==1)):return 'ambiguous_direction',None
    if len(payload[0])!=sizes[0]:return 'incomplete_first_payload',None
    head=quic.initial_header(bytes(payload[0]))
    if head is None:return 'first_not_supported_quic_initial',None
    h,_=head
    crypto=quic.CryptoPair()
    crypto.setup_initial(h.destination_cid,is_client=False,version=h.version)
    ctx=dict(pn=0,initial=crypto,chunks={},client_scid=h.source_cid,authenticated=False,reused=False)
    # Check all client long-header packets for tuple reuse and authenticate all required CRYPTO fragments.
    for dd,raw,size in zip(direc,payload,sizes,strict=True):
        if dd<0 or not raw or raw[0]&0xc0!=0xc0:continue
        if len(raw)!=size:return 'truncated_long_header',None
        body=bytes(raw);head=quic.initial_header(body)
        if head is not None:quic.client_initial(ctx,body,*head)
    if not ctx['authenticated']:return 'unauthenticated',None
    if ctx['reused']:return 'ambiguous_quic_connection',None
    before=ext.EXTRA['ech_including_grease']
    hello=quic.observed_hello(ctx['chunks'])
    if hello is None:
        return ('ECH_including_GREASE' if ext.EXTRA['ech_including_grease']>before else 'missing_hello_sni'),None
    host,alpn=hello
    if 'h3' not in alpn:return 'without_h3_offer',None
    lab=ext.service(host)
    if lab not in ext.NAMES:return 'outside_53',None
    length=min(len(tm),30)
    tm=np.asarray(tm[:length],dtype='f8');dr=direc[:length];sz=np.asarray(sizes[:length])
    if not np.all(np.isfinite(tm)) or np.any(np.diff(tm)<0):return 'invalid_clock',None
    if set(dr)!={-1,1}:return 'one_direction',None
    if any(len(body)!=size for body,size in zip(payload[:length],sz)):return 'prefix_size_mismatch',None
    if not np.all((sz>0)&(sz<65536)):return 'invalid_udp_size',None
    dt=np.r_[0,np.rint(np.diff(tm)*1e6)//1000]
    if np.any(dt>np.iinfo('i4').max):return 'time_overflow',None
    x=np.zeros((3,30),dtype='<i4');x[:,:length]=[dt,dr,sz]
    return 'eligible',(lab,x)
def session(idx,rec):
    path=WORK/f'{idx:04}.json';raw=path.read_bytes()
    assert len(raw)==rec['raw'] and zlib.crc32(raw)==rec['crc']
    d=json.loads(raw);counts=Counter();contexts=Counter();ret=[]
    for key,r in d.items():
        meta=r['flow_metadata']
        exact=(meta.get('BF_label_source')=='netstat' and meta.get('BF_labeling_type')=='exact' and meta.get('BF_label')=='Meet')
        a=str(meta.get('BF_activity','')).lower()
        context='exact_meet_call' if exact and a in ('videocall','audiocall') else ('exact_meet_other' if exact else 'other')
        reason,row=decode(key,r)
        counts[reason]+=1
        contexts[(context,reason)]+=1
        if row is not None:
            name,x=row;ret.append((x,name,idx,context))
    return dict(session=idx,sha256=digest(raw),app_folder_meet=rec['app']=='Meet',flows=len(d),reasons=dict(counts),
                context_funnel=[dict(context=c,stage=r,n=v) for (c,r),v in sorted(contexts.items())]),ret
def run(stage):
    s=json.loads((HERE/'source_lock.json').read_text())
    deps=[HERE/f for f in ('PLAN.md','archive.py','extract.py','source_lock.json')]
    deps+=[HERE.parent/'extract_lock.json',HERE.parent/'vis_pages/extraction.json']
    ext.bind(HERE/'extract_lock.json',dict(files={str(f.relative_to(ext.ROOT)):ext.sha(f) for f in deps}))
    groups=defaultdict(list);receipts=[]
    for i in (s['pilot'] if stage=='pilot' else range(len(s['files']))):
        info,rows=session(i,s['files'][i]);receipts.append(info)
        for x,name,idx,ctx in rows:
            key=next(quic.canonical_rows(x[None]));groups[key].append((name,idx,ctx))
    if stage=='pilot':
        write(HERE/'pilot_schema.json',dict(sessions=receipts,eligible_unique=len(groups),public_columns='No model used'))
        print('usable endpoints in pilot',len(groups));return
    kept=[(k,rows[0]) for k,rows in groups.items() if len(set(row[0] for row in rows))==1]
    x=np.frombuffer(b''.join(k for k,_ in kept),dtype='<i4').reshape(-1,3,30)
    if len(x): mask,over=ext.check_refs(x)
    else:mask=np.empty(0,dtype=bool);over={}
    ref=set()
    for file in [ext.HERE/'sample.npz',ext.HERE/'vis_pages/sample.npz',ext.HERE.parent/'unseen_april/s_202504.npz']:
        with np.load(file) as z:ref.update(quic.canonical_rows(z['X']))
    extra_hits=np.array([k in ref for k,_ in kept],dtype=bool)
    mask &= ~extra_hits
    final=[row for (_,row),ok in zip(kept,mask,strict=True) if ok]
    label=np.array([ext.NAMES.index(row[0]) for row in final],dtype='i2')
    idx=np.array([row[1] for row in final],dtype='i4')
    ctx=np.array([row[2] for row in final],dtype='U18')
    file=WORK/'eligible_private.npz'
    np.savez_compressed(file,X=x[mask],y=label,session=idx,site=np.full(len(label),'Napoli'),selection=ctx)
    result=dict(extraction_lock=ext.sha(HERE/'extract_lock.json'),sample=ext.sha(file),sample_local_only=True,
                source=ext.sha(HERE/'source_lock.json'),receipts=receipts,retained=len(final),sessions_retained=len(set(idx)),
                total_flows=sum(r['flows'] for r in receipts),reasons=dict(sum((Counter(r['reasons']) for r in receipts),Counter())),
                unique_inputs=len(groups),additional_prior_hits=int(extra_hits.sum()),prior_comparison=over,
                counts=[dict(context=c,label=n,n=count) for (c,n),count in sorted(Counter((v[2],v[0]) for v in final).items())])
    ext.bind(HERE/'extraction.json',result)
    print('retained',len(final),'supported services',len(set(label)),'sessions',len(set(idx)),flush=True)
if __name__=='__main__':run(sys.argv[1])
