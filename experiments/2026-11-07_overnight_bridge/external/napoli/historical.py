"""Read authenticated legacy public handshake metadata; app/process ownership is an independent annotation."""
from collections import Counter,defaultdict
import re,struct,json,sys
from pathlib import Path
import numpy as np
import extract as ref
from extract import quic,ext,HERE,WORK,write
from aioquic.quic import crypto
from aioquic.quic.crypto import CryptoError
Q50=0x51303530
D29=0xff00001d
SALTS={Q50:'504574efd066fe2f9d945cfcdbd3a7f0d3b56b45',D29:'afbfec289993d24c9e9786f19c6111e04390a899'}
def header(raw):
    if len(raw)<8 or raw[0]&0xf0!=0xc0:return
    if int.from_bytes(raw[1:5],'big') not in SALTS:return
    b=quic.Buffer(data=raw)
    try:
        h=quic.pull_quic_header(b)
        if h.packet_type==quic.QuicPacketType.INITIAL:return h,b.tell()
    except (ValueError,IndexError):return
def setup(h):
    alg=crypto.cipher_suite_hash(crypto.INITIAL_CIPHER_SUITE)
    initial=crypto.hkdf_extract(alg,bytes.fromhex(SALTS[h.version]),h.destination_cid)
    sk=crypto.hkdf_expand_label(alg,initial,b'client in',b'',alg.digest_size)
    c=crypto.CryptoPair()
    c.recv.setup(cipher_suite=crypto.INITIAL_CIPHER_SUITE,secret=sk,version=h.version)
    return c
def q50_sni(clear):
    b=quic.Buffer(data=clear)
    if b.pull_uint8()!=8 or b.pull_uint_var()!=0:return
    data=b.pull_bytes(b.pull_uint_var())
    if len(data)<16 or data[:4]!=b'CHLO':return
    n,reserved=struct.unpack_from('<HH',data,4)
    if not (1<n<=160 and reserved==0 and 8+n*8<=len(data)):return
    base=8+n*8;seen={};prev=0
    for j in range(n):
        tag,end=struct.unpack_from('<4sI',data,8+8*j)
        if tag in seen or not (prev<=end<=len(data)-base):return
        seen[tag]=data[base+prev:base+end];prev=end
    if base+prev!=len(data):return
    host=seen.get(b'SNI\0',b'')
    if re.fullmatch(rb'[a-zA-Z0-9.-]{1,253}',host):return host.decode('ascii').lower().rstrip('.')
def decode(key,r):
    if key.rsplit(',',1)[-1].strip()!='17':return 'other_transport',None
    d=r['packet_data']
    src,dst,t,sz,raw,flags=(d[k] for k in ('src_port','dst_port','timestamp','L4_payload_bytes','L4_raw_payload','packet_dir'))
    if not src or not all(len(v)==len(src) for v in [dst,t,sz,raw,flags]):return 'missing_sequence',None
    if src[0]==443 or dst[0]!=443:return 'other_first_udp',None
    c=src[0];dr=np.where((np.array(src)==c)&(np.array(dst)==443),1,np.where((np.array(src)==443)&(np.array(dst)==c),-1,0))
    code=np.asarray(flags)
    if (dr==0).any() or not np.isin(code,[0,1]).all() or not np.all((code==code[0])==(dr==1)):return 'ambiguous_direction',None
    h0=header(bytes(raw[0]))
    if h0 is None:return 'other_version_or_midflow',None
    h=h0[0];ctx=dict(initial=setup(h),pn=0,chunks={},client_scid=h.source_cid,authenticated=False,reused=False)
    site=set()
    for body,sgn,size in zip(raw,dr,sz,strict=True):
        if sgn<0 or not body or body[0]&0xf0!=0xc0:continue
        hh=header(bytes(body))
        if hh is None:continue
        hh,off=hh
        if len(body)!=size or (hh.version,hh.destination_cid,hh.source_cid)!=(h.version,h.destination_cid,h.source_cid):
            return 'tuple_reuse_or_truncated_initial',None
        buf=bytes(body)
        if h.version==D29:
            quic.client_initial(ctx,buf,hh,off)
        else:
            try:
                _,clear,pn=ctx['initial'].decrypt_packet(buf[:hh.packet_length],off,ctx['pn'])
            except CryptoError:continue
            ctx['authenticated']=True;ctx['pn']=max(ctx['pn'],pn+1)
            try:name=q50_sni(clear)
            except (ValueError,IndexError):name=None
            if name:site.add(name)
    if ctx['reused'] or not ctx['authenticated']:return 'failed_authentication_or_reuse',None
    if h.version==D29:
        hello=quic.observed_hello(ctx['chunks'])
        if hello is None or not set(hello[1]).intersection({'h3','h3-29'}):return 'no_clear_http3_draft_hello',None
        site.add(hello[0])
    if len(site)!=1:return 'ambiguous_or_missing_complete_CHLO',None
    label=ext.service(site.pop())
    if label not in ext.NAMES:return 'outside_map',None
    l=min(30,len(sz));times=np.asarray(t[:l],dtype='f8');sizes=np.asarray(sz[:l])
    if len(set(dr[:l]))<2:return 'one_direction',None
    if not np.isfinite(times).all() or (np.diff(times)<0).any():return 'invalid_time',None
    if not np.all((sizes>0)&(sizes<65536)) or any(len(v)!=s for v,s in zip(raw[:l],sizes)):return 'invalid_size',None
    gaps=np.r_[0,np.rint(np.diff(times)*1e6)//1000]
    if (gaps>np.iinfo('i4').max).any():return 'time_overflow',None
    x=np.zeros((3,30),dtype='<i4');x[:,:l]=[gaps,dr[:l],sizes]
    return 'eligible',(label,x)
def run(stage):
    s=json.loads((HERE/'source_lock.json').read_text())
    deps=[HERE/f for f in ['HISTORICAL.md','source_lock.json','extract_lock.json','historical.py']]
    ext.bind(HERE/'legacy_design.json',dict(files={p.name:ext.sha(p) for p in deps}))
    rows=defaultdict(list);receipts=[]
    for i in (s['pilot'] if stage=='pilot' else range(len(s['files']))):
        item=s['files'][i];path=WORK/f'{i:04}.json'
        raw=path.read_bytes();assert len(raw)==item['raw'] and ref.zlib.crc32(raw)==item['crc']
        counts=Counter()
        for k,r in json.loads(raw).items():
            reason,res=decode(k,r);counts[reason]+=1
            if res is None:continue
            lab,x=res;meta=r['flow_metadata'];a=str(meta.get('BF_activity','')).lower()
            call=meta.get('BF_labeling_type')=='exact' and meta.get('BF_label_source')=='netstat' and meta.get('BF_label')=='Meet' and a in ('videocall','audiocall')
            version='Q050' if bytes(r['packet_data']['L4_raw_payload'][0][1:5])==b'Q050' else 'draft29'
            key=next(quic.canonical_rows(x[None]));rows[key].append((lab,i,version,call))
        receipts.append(dict(session=i,sha256=ref.digest(raw),reasons=dict(counts)))
    if stage=='pilot':
        print('pilot eligible',len(rows),'activities and versions',dict(Counter((r[0][2],r[0][3]) for r in rows.values())))
        return
    kept=[(k,v[0]) for k,v in rows.items() if len({a[0] for a in v})==1]
    x=np.frombuffer(b''.join(k for k,v in kept),dtype='<i4').reshape(-1,3,30)
    mask,over=ext.check_refs(x) if len(x) else (np.empty(0,bool),{})
    prior=set()
    for path in [ext.HERE/'sample.npz',ext.HERE/'vis_pages/sample.npz',ext.HERE.parent/'unseen_april/s_202504.npz',WORK/'eligible_private.npz']:
        with np.load(path) as z:prior.update(quic.canonical_rows(z['X']))
    repeat=np.array([k in prior for k,v in kept],dtype=bool)
    mask &= ~repeat;values=[v for (_,v),ok in zip(kept,mask) if ok]
    target=WORK/'historical_private.npz'
    y=np.array([ext.NAMES.index(r[0]) for r in values],dtype='i2');ids=np.array([r[1] for r in values],dtype='i4')
    np.savez_compressed(target,X=x[mask],y=y,session=ids,site=np.full(len(y),'Napoli'),selection=np.array([r[2] for r in values],dtype='U8'),
                        exact_meet_call=np.array([r[3] for r in values],dtype=bool))
    ext.bind(HERE/'legacy_extraction.json',dict(design=ext.sha(HERE/'legacy_design.json'),sample=ext.sha(target),retained=len(y),
        sessions=len(set(ids)),counts=[dict(service=name,version=v,exact_meet_call=c,n=n) for (name,v,c),n in sorted(Counter((r[0],r[2],r[3]) for r in values).items())],
        reasons=dict(sum([Counter(a['reasons']) for a in receipts],Counter())),receipts=receipts,prior_matches=int(repeat.sum()),prior_comparison=over))
    print('historical eligible',len(y),len(set(y)),len(set(ids)),flush=True)
if __name__=='__main__':run(sys.argv[1])
