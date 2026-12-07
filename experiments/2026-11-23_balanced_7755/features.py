"""Only packet size/direction/IPT and optional whole-flow counters/histograms.

No names, addresses, ports, absolute timestamps, month, row IDs, CID/token values.
The optional visible scope uses four allowlisted, non-decrypted QUIC fields.
The no-IPT feature matrix is exactly invariant to all time inputs.
"""
import numpy as np
def stats69(s,arm):
    s=np.maximum(np.asarray(s,dtype='f4'),0).copy()
    if arm=='no_ipt':s[:,20:]=0
    out=[np.log1p(s[:,:4])/10]
    for lo in [4,12]:
        h=s[:,lo:lo+8];out.extend([h/np.maximum(h.sum(1,keepdims=True),1),np.log1p(h)/10])
    out.append(np.log1p(s[:,20:21])/10)
    for lo in [21,29]:
        h=s[:,lo:lo+8];out.extend([h/np.maximum(h.sum(1,keepdims=True),1),np.log1p(h)/10])
    return np.concatenate(out,1)
def packet_features(x,arm):
    x=np.asarray(x,dtype='f4');size=x[:,2];direction=x[:,1];valid=direction!=0
    out=[size/1500,direction,size*direction/1500]
    for sign in [1,-1]:out.append(np.cumsum(size*(direction==sign),1)/45000)
    for mask in [valid,direction==1,direction==-1]:
        count=mask.sum(1);den=np.maximum(count,1);total=(size*mask).sum(1);mean=total/den
        var=(((size-mean[:,None])**2)*mask).sum(1)/den
        low=np.where(mask,size,np.inf).min(1);low[count==0]=0
        high=np.where(mask,size,0).max(1)
        out.append(np.stack([count/30,np.log1p(total)/12,mean/1500,np.sqrt(var)/1500,low/1500,high/1500],1))
    changes=np.concatenate([np.zeros((len(x),1),bool),(direction[:,1:]!=direction[:,:-1])&valid[:,1:]],1)
    run=np.cumsum(changes,1);out.append(changes.sum(1,keepdims=True)/30)
    for j in range(8):
        mask=(run==j)&valid;count=mask.sum(1);total=(size*mask).sum(1);sign=(direction*mask).sum(1)/np.maximum(count,1)
        out.append(np.stack([count/30,np.log1p(total)/12,sign],1))
    if arm=='with_ipt':
        t=x[:,0];mean=t.sum(1,keepdims=True)/np.maximum(valid.sum(1,keepdims=True),1)
        out.extend([np.log1p(t)/12,np.log1p(t/np.maximum(mean,1))/8])
        for mask in [valid,direction==1,direction==-1]:
            den=np.maximum(mask.sum(1),1);tt=t*mask;mu=tt.sum(1)/den
            out.append(np.stack([np.log1p(tt.sum(1)),np.log1p(mu),np.log1p(np.sqrt((((t-mu[:,None])**2)*mask).sum(1)/den)),np.log1p(tt.max(1))],1)/15)
    return np.concatenate(out,1).astype('f4')
def visible12(q):
    q=np.asarray(q);assert q.ndim==2 and q.shape[1]==4 and np.isfinite(q).all() and (q>=0).all()
    values=[]
    for col in [0,1]:
        v=q[:,col];known=[v==0,v==1,v==0x6b3343cf];values.extend(known+[~(known[0]|known[1]|known[2])])
    values.extend([np.log1p(q[:,2].astype('f4'))/10,np.log1p(q[:,3].astype('f4'))/10,q[:,2]>0,q[:,3]>0])
    return np.column_stack(values).astype('f4')
def event_features(e):
    e=np.asarray(e);assert e.ndim==2 and e.shape[1]==30 and (e>=0).all() and (e<=255).all()
    bits=((e.astype('u1')[:,:,None]&np.array([1,2,4,8,16,128],dtype='u1'))!=0).astype('f4')
    first=np.where(bits.any(1),bits.argmax(1)/30,1).astype('f4')
    return np.concatenate([bits.reshape(len(e),180),bits.sum(1)/30,first],1)
def burst25(x):
    """Direction runs ('bursts') of the first 30 packets: for the first 8 runs, signed log bytes, packet count and
    the size of the run's last packet (a response-size fingerprint), plus the number of runs. Packet sizes/directions only."""
    x=np.asarray(x,dtype='f4');d=x[:,1];sz=x[:,2];valid=d!=0
    ch=np.ones_like(valid);ch[:,1:]=d[:,1:]!=d[:,:-1];ch&=valid
    rid=np.cumsum(ch,1)-1;rid[~valid]=-1;pos=np.arange(30)[None];cols=[]
    for k in range(8):
        mk=rid==k;n=mk.sum(1);b=(sz*mk).sum(1);sg=(d*mk).sum(1)/np.maximum(n,1)
        last=np.where(mk,pos,-1).max(1);tail=np.where(last>=0,sz[np.arange(len(sz)),np.maximum(last,0)],0)
        cols+=[sg*np.log1p(b)/12,n/30,tail/1500]
    cols.append((rid.max(1)+1)/30)
    return np.stack(cols,1).astype('f4')
def features(x,s,arm,scope,q=None,e=None):
    if scope=='stats_burst':
        assert x is not None,'Burst features need the first 30 packets'
        return np.ascontiguousarray(np.concatenate([stats69(s,arm),burst25(x)],1))
    if scope=='events_first30':
        assert e is not None,'First30 visible QUIC packet types required'
        return np.ascontiguousarray(event_features(e))
    if scope=='events_full':
        assert q is not None and e is not None,'Visible QUIC fields and first30 packet types required'
        return np.ascontiguousarray(np.concatenate([stats69(s,arm),visible12(q),event_features(e)],1))
    if scope=='visible':
        assert q is not None,'Visible QUIC metadata required'
        return np.ascontiguousarray(np.concatenate([stats69(s,arm),visible12(q)],1))
    if scope=='stats':return np.ascontiguousarray(stats69(s,arm))
    if scope=='ratios':return ratio_features(s,arm)
    p=packet_features(x,arm)
    if scope=='hybrid':p=np.concatenate([p,stats69(s,arm)],1)
    return np.ascontiguousarray(p,dtype='f4')

def ratio_features(s,arm):
    """Explicit whole-flow interactions; no assumptions equating L3/L4 bytes.

    Mean bytes/packet, directional balance, histogram shape and (with time)
    rates expose relationships axis-aligned splits otherwise approximate.
    """
    s=np.maximum(np.asarray(s,dtype='f4'),0);b=s[:,:2];n=s[:,2:4]
    bt=b.sum(1,keepdims=True);nt=n.sum(1,keepdims=True)
    bf=b[:,:1]/np.maximum(bt,1);nf=n[:,:1]/np.maximum(nt,1)
    out=[stats69(s,arm),np.log1p(b/np.maximum(n,1))/10,np.log1p(bt/np.maximum(nt,1))/10,bf,nf,
         (np.log1p(b[:,:1])-np.log1p(b[:,1:2]))/15,(np.log1p(n[:,:1])-np.log1p(n[:,1:2]))/15,bf-nf]
    hist=[]
    for lo in [4,12]:
        h=s[:,lo:lo+8];h=h/np.maximum(h.sum(1,keepdims=True),1);hist.append(h)
        out.extend([(h*np.arange(8,dtype='f4')).sum(1,keepdims=True)/7,-(h*np.log(np.maximum(h,1e-10))).sum(1,keepdims=True)/np.log(8)])
    a,z=hist;out.extend([np.minimum(a,z).sum(1,keepdims=True),np.abs(a-z).sum(1,keepdims=True)/2,(a*z).sum(1,keepdims=True)])
    if arm=='with_ipt':
        duration=np.maximum(s[:,20:21],1e-6)
        out.extend([np.log1p(b/duration)/25,np.log1p(n/duration)/25,np.log1p(bt/duration)/25,np.log1p(nt/duration)/25,
                    np.log1p(duration/np.maximum(n,1))/15,np.log1p(duration/np.maximum(nt,1))/15])
        for lo in [21,29]:
            h=s[:,lo:lo+8];h=h/np.maximum(h.sum(1,keepdims=True),1)
            out.extend([(h*np.arange(8,dtype='f4')).sum(1,keepdims=True)/7,-(h*np.log(np.maximum(h,1e-10))).sum(1,keepdims=True)/np.log(8)])
    return np.ascontiguousarray(np.concatenate(out,1),dtype='f4')
