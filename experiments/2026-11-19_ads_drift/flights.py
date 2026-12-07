"""Visible, identity-free packet and directional exchange features."""
import numpy as np
def log(x):return np.log1p(np.maximum(0,x))
def geometry(x,s,e):
    dt=x[:,0].astype('f4');d=x[:,1];sz=x[:,2].astype('f4');n=len(x)
    active=d!=0;count=active.sum(1);clock=np.cumsum(dt,axis=1)
    features=[log(s[:,:4]),log(s[:,20:21]),log(e[:,:3]),e[:,3:],log(s[:,4:20]),log(s[:,21:]),
              np.log1p(sz)*d,log(dt)]
    for cut in (0,96,384):
        use=active&(sz>cut); pos=np.arange(1,31)[None,:]
        prev=np.maximum.accumulate(np.where(use,pos,0),axis=1)
        prev=np.pad(prev[:,:-1],((0,0),(1,0)))
        begin=use&((prev==0)|(d!=np.take_along_axis(d,np.maximum(0,prev-1),axis=1)))
        tag=np.cumsum(begin,axis=1)-1;parts=[begin.sum(1)]
        # Relative gaps reduce dependence on the access network's latency scale.
        base=np.maximum(1,np.min(np.where(begin&(clock>0),clock,np.inf),axis=1));base=np.minimum(65000,base)
        for j in range(6):
            mask=use&(tag==j);c=mask.sum(1);vol=(sz*mask).sum(1)
            first=np.min(np.where(mask,clock,np.inf),axis=1);end=np.max(np.where(mask,clock,0),axis=1)
            first=np.where(c,first,0);span=np.maximum(0,end-first)
            sign=(d*mask).sum(1)/np.maximum(1,c)
            parts.extend([sign*log(vol),c,log(span/base),log(first/base)])
        features.append(np.column_stack(parts))
    for j,sign in enumerate((1,-1)):
        m=d==sign;pack=s[:,2+j];by=s[:,j];seen=m.sum(1);volume=(m*sz).sum(1)
        total=np.maximum(1,s[:,0]+s[:,1]);prefix=np.maximum(1,sz.sum(1))
        features.append(np.column_stack([seen/np.maximum(1,pack),volume/prefix,by/total,
                        log(by/np.maximum(1,pack)),log(np.maximum(0,pack-seen)),np.sum((sz>=1100)&m,1),
                        np.sum((sz<96)&m,1),log((m*dt).sum(1)),log(np.where(m,dt,0).max(1))]))
    return np.column_stack(features).astype('f4')
def headers(q,events):
    # The exporter can consult SNI while computing QUIC_MULTIPLEXED (q[:,4]).
    # Omit it here for all classifier families. Retain only header fields.
    q=q.astype('f8');out=[q[:,[2,3,5,6,7,8]],np.column_stack([(q[:,i]==val) for i in (0,1) for val in [0,1,0x6b3343cf]]),
        (q[:,0]==q[:,1])[:,None],events]
    for bit in range(8):
        mask=(events.astype('i4')&(1<<bit))!=0
        out.append(np.column_stack([mask.sum(1),np.where(mask,np.arange(30),30).min(1)]))
    return np.column_stack(out).astype('f4')

def ledger(x,s):
    """Estimate unobserved payload totals under both prevalent IP+UDP overheads.

    Keep both hypotheses and histogram-consistency flags. Never treat inferred
    bytes as an observation when more than one datagram is unobserved.
    """
    size=x[:,2].astype('f8');direction=x[:,1];parts=[]
    edges=np.array([16,32,64,128,256,512,1025])
    idx=np.searchsorted(edges,size,side='right')
    lower=np.array([0,16,32,64,128,256,512,1025])
    upper=np.array([15,31,63,127,255,511,1024,65535])
    for j,d in enumerate([1,-1]):
        m=direction==d;cnt=m.sum(1)
        pack=s[:,2+j].astype('f8');wire=s[:,j].astype('f8')
        rem=pack-cnt;visible=(m*size).sum(1)
        hist=np.column_stack([((idx==i)&m).sum(1) for i in range(8)])
        residue=s[:,4+8*j:12+8*j]-hist
        floor=residue@lower;ceiling=residue@upper
        values=[np.sign(rem)*log(abs(rem)),(rem==0),(rem==1),(rem==2),log(np.maximum(0,residue).sum(1))]
        for ov in [28,48]:
            hidden=wire-ov*pack-visible;per=hidden/np.maximum(1,rem)
            values.extend([np.sign(hidden)*log(abs(hidden)),np.sign(per)*log(abs(per)),(hidden>=floor)&(hidden<=ceiling),
                           (hidden/np.maximum(1,wire)),np.where(rem==1,np.clip(hidden,-200,2000),-300)/1500,
                           (rem==0)&(abs(hidden)<=1)])
        values.extend((np.sign(residue)*log(abs(residue))).T)
        parts.append(np.column_stack(values))
    return np.column_stack(parts).astype('f4')
