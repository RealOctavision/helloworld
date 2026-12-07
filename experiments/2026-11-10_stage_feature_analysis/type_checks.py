"""Step 1-2: QUIC_PACKETS alignment/semantics checks and size-direction rule agreement on CESNET.
Bit meaning from ipfixprobe quic_parser.hpp: 1 Initial, 2 0-RTT, 4 Handshake, 8 Retry, 16 VN, 128 = stored QUIC fixed bit.
A datagram with no long-header flag (value 128 or 0) is 'no long-header type detected', NOT proven 1-RTT."""
from pathlib import Path
import json, collections, numpy as np
HERE=Path(__file__).resolve().parent; ROOT=HERE.parents[1]
z=np.load(HERE/'stage_features_sample.npz'); t=np.load(HERE/'quic_types_sample.npz')
ppi=np.load(ROOT/'experiments/2026-10-28_data_audit/ppi.npy',mmap_mode='r')
LH=0x1F
def rule(d,s):
    srv=np.flatnonzero(d<0)
    if not len(srv): return -1
    c=np.flatnonzero((d>0)&(s<200)&(np.arange(len(d))>srv[0]))
    return int(c[0]) if len(c) else -1
res={}
for split in ['tr','te']:
    X=np.asarray(ppi[z['rows_'+split]]); QP=t['QP_'+split].astype(int); V=t['V_'+split]
    D=X[:,:,1]; S=X[:,:,2]; n=(D!=0).sum(1); N=len(X)
    valid=D!=0
    pad_nonzero=((~valid)&(QP!=0)).any(1).mean()
    vals=collections.Counter(QP[valid].tolist())
    zero_in_valid=(valid&(QP==0)).sum()/valid.sum()
    first_init=((QP[:,0]&1)>0).mean(); first_client=(D[:,0]>0).mean()
    # RFC 9000 14.1: client datagrams carrying Initial must be >=1200 B. Test alignment offsets -1,0,+1.
    def compliance(off):
        ok=tot=0
        for k in range(30):
            j=k+off
            if j<0 or j>=30: continue
            m=valid[:,j]&(D[:,j]>0)&((QP[:,k]&1)>0)
            tot+=m.sum(); ok+=(m&(S[:,j]>=1200)).sum()
        return float(ok/tot) if tot else None
    comp={off:compliance(off) for off in (-1,0,1)}
    ver=collections.Counter(V.tolist()).most_common(6)
    # step 2: categories and rule agreement
    cats=collections.Counter(); agree=collections.defaultdict(lambda:[0,0,0]); tcH=collections.defaultdict(list); after=collections.Counter(); nolh_before=0
    for i in range(N):
        k=n[i]; d=D[i,:k]; s=S[i,:k]; q=QP[i,:k]
        lh=(q&LH)>0
        ch=np.flatnonzero((d>0)&((q&4)>0))
        if len(ch) and (~lh[:ch[0]]).any(): nolh_before+=1
        if k==0 or not lh[0] or not len(ch): cat='판정 불가'
        elif ((q&2)>0).any(): cat='0-RTT 포함'
        elif ((q&(8|16))>0).any(): cat='Retry·VN 포함'
        elif (~lh[:ch[0]]).any(): cat='유형 혼합'
        else: cat='일반'
        cats[cat]+=1
        if cat=='판정 불가': continue
        b=rule(d,s); r=ch[0]
        agree[cat][0]+=1; agree[cat][1]+=int(b==r); agree[cat][2]+=int(b>=0 and abs(b-r)<=1)
        tcH[cat].append(r)
        if cat=='일반' and lh[r+1:].any(): after['LH after boundary']+=1
        if cat=='일반': after['normal']+=1
        if cat=='일반' and b>=0:
            after['rule found']+=1; after['LH after rule']+=int(lh[b+1:].any())
    res[split]=dict(flows=int(N),padding_nonzero_flows=float(pad_nonzero),zero_in_valid=float(zero_in_valid),
        top_values={str(k):v for k,v in vals.most_common(12)},first_has_initial=float(first_init),first_is_client=float(first_client),
        client_initial_ge1200_by_offset={str(k):v for k,v in comp.items()},
        versions=[(hex(v),c) for v,c in ver],categories=dict(cats),
        agreement={c:dict(n=a[0],exact=a[1]/a[0],within1=a[2]/a[0]) for c,a in agree.items()},
        boundary_packet_median={c:float(np.median(v))+1 for c,v in tcH.items()},
        boundary_packet_p10_p90={c:[float(np.percentile(v,10))+1,float(np.percentile(v,90))+1] for c,v in tcH.items()},
        normal_with_longheader_after_boundary=after['LH after boundary']/max(after['normal'],1),
        normal_with_longheader_after_rule=after['LH after rule']/max(after['rule found'],1),normal_rule_found=after['rule found'],
        flows_with_noLH_before_first_client_handshake=nolh_before/N)
(HERE/'type_checks.json').write_text(json.dumps(res,ensure_ascii=False,indent=1))
print(json.dumps(res,ensure_ascii=False,indent=1))
