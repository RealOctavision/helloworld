import sys,collections,json,glob,statistics
sys.path.insert(0,'/private/tmp/claude-501/-Users-ss020--claude-spares-spare-Nu9l8v/d9811ec8-872b-467f-b767-3036c068ddd0/scratchpad')
from pcaplib import pkts,udp
import struct
def ptype(p):
    if not p[0]&0x80: return 'S'
    ver=struct.unpack('>I',p[1:5])[0]
    t=(p[0]>>4)&3
    if ver==1: return {0:'I',1:'Z',2:'H',3:'R'}[t]
    if ver==0x6b3343cf: return {1:'I',2:'Z',3:'H',0:'R'}[t]  # QUIC v2
    if ver==0: return 'V'
    return {0:'I',1:'Z',2:'H',3:'R'}[t]
def proxy(seq):
    seen=False
    for i,(d,s) in enumerate(seq):
        if d<0: seen=True
        elif seen and s<200: return i
    return None
rows=[]
for path in sorted(glob.glob(sys.argv[1]+'/**/capture.pcap',recursive=True)):
    flows=collections.OrderedDict()
    for lt,t,d in pkts(path):
        r=udp(lt,d)
        if not r: continue
        s,sp,dd,dp,p=r
        if 443 not in (sp,dp) or len(p)<5: continue
        cli=dp==443; key=(s,sp,dd,dp) if cli else (dd,dp,s,sp)
        flows.setdefault(key,[]).append((1 if cli else -1,len(p),ptype(p),t))
    for v in flows.values():
        if not(v[0][2]=='I' and v[0][0]==1): continue
        v=v[:30]
        # truth: first client datagram starting with Handshake packet (carries client Finished)
        tb=next((i for i,x in enumerate(v) if x[0]>0 and x[2]=='H'),None)
        if tb is None: tb_short=next((i for i,x in enumerate(v) if x[0]>0 and x[2]=='S'),None)
        srv_hs=sum(x[1] for x in v[:tb] if x[0]<0 and x[2] in 'IH') if tb is not None else None
        b=proxy([(x[0],x[1]) for x in v])
        pf2=sum(x[1] for x in v[:b] if x[0]<0) if b is not None else None
        first_srv=next((x for x in v if x[0]<0),None)
        rows.append(dict(site=path.split('/')[-2],n=len(v),true_b=tb,proxy_b=b,true_f2=srv_hs,proxy_f2=pf2,
            first_client_size=v[0][1],n_client_initial=sum(1 for x in v if x[0]>0 and x[2]=='I'),
            first_server_size=first_srv[1] if first_srv else None,
            rtt_ms=round((first_srv[3]-v[0][3])*1000,1) if first_srv else None,
            types=''.join(('+' if x[0]>0 else '-')+x[2] for x in v[:14])))
ok=[r for r in rows if r['true_b'] is not None]
both=[r for r in ok if r['proxy_b'] is not None]
res=dict(flows=len(rows),sites=len({r['site'] for r in rows}),with_true_boundary=len(ok),
 boundary_exact=sum(r['proxy_b']==r['true_b'] for r in both),boundary_pm1=sum(abs(r['proxy_b']-r['true_b'])<=1 for r in both),n_both=len(both),
 f2_within5=sum(abs(r['proxy_f2']-r['true_f2'])<=0.05*max(r['true_f2'],1) for r in both),
 f2_within10=sum(abs(r['proxy_f2']-r['true_f2'])<=0.10*max(r['true_f2'],1) for r in both),
 true_b_dist=sorted(collections.Counter(r['true_b'] for r in ok).items()),
 true_b_median=statistics.median(r['true_b'] for r in ok),
 first_client_size=collections.Counter(r['first_client_size'] for r in rows).most_common(5),
 n_client_initial=collections.Counter(r['n_client_initial'] for r in rows).most_common(5))
print(json.dumps(res,indent=1))
json.dump(dict(summary=res,rows=rows),open(sys.argv[2],'w'),ensure_ascii=False)
print([r['types'] for r in both if r['proxy_b']!=r['true_b']][:6])
