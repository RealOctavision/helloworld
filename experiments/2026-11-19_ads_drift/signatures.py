"""Sparse empirical service evidence from repeated directional packet subsequences.

Exact 30-packet groups are kept disjoint. Keys below are partial signatures that
can recur across independently assigned groups. No endpoint identifier is used.
"""
from shared import *
from sequence import source

def roll(values,salt):
    h=np.full(len(values),14695981039346656037 ^ (salt*1099511628211),'u8')
    for c in values.T:h=(h^(c.astype('i8')+4096).astype('u8'))*np.uint64(1099511628211)
    return h

def signature(x,s):
    direction=x[:,1].astype('i4');size=x[:,2].astype('i4');signed=direction*size
    clock=np.log1p(x[:,0].clip(0));keys=[];valid=[]
    def add(v,ok):
        keys.append(roll(v,len(keys)+1));valid.append(ok)
    active=direction!=0;n=active.sum(1)
    for step in (4,32):
        a=(size+step//2)//step*direction
        for lo,hi in [(0,6),(3,10),(8,16),(14,24),(0,14)]:
            add(a[:,lo:hi],n>=hi-1)
    # Matching client and server in their own order tolerates interposed packets
    # in the other direction. Fine and coarse keys offer a backoff path.
    two=[]
    for cut in (0,95):
        views=[]
        for sign in (1,-1):
            mask=(direction==sign)&(size>cut);rank=np.argsort(~mask,axis=1,kind='stable')
            z=np.take_along_axis(size,rank,1);cnt=mask.sum(1)
            z=np.where(np.arange(30)<cnt[:,None],z,-512)
            last=np.take_along_axis(z,np.maximum(0,cnt[:,None]-np.arange(1,5)),1)
            views.append((z,cnt,last))
            for lo,hi,step in [(0,5,4),(2,8,8),(0,9,32)]:
                add((z[:,lo:hi]+step//2)//step,cnt>=hi-1)
            add(np.column_stack([(last+2)//4,np.minimum(cnt,18)]),cnt>=4)
        a,ac,al=views[0];b,bc,bl=views[1]
        add(np.column_stack([(a[:,:4]+4)//8,(b[:,:4]+4)//8]),(ac>=3)&(bc>=3))
        add(np.column_stack([(a[:,1:5]+8)//16,(bl+8)//16]),(ac>=4)&(bc>=4))
        add(np.column_stack([(al+8)//16,(bl+8)//16]),(ac>=4)&(bc>=4))
    # Flow totals disambiguate common handshake prefixes. Preserve ratios and
    # count bands across small access-network variations.
    count=np.rint(np.log1p(s[:,2:4])*5).astype('i4');volume=np.rint(np.log1p(s[:,:2])*5).astype('i4')
    for part in [signed[:,:4],signed[:,4:9],signed[:,9:15]]:
        add(np.column_stack([np.rint(part/32).astype('i4'),count,volume]),n>=len(part.T))
    add(np.column_stack([np.rint(signed[:,:7]/32).astype('i4'),np.rint(clock[:,:7]*2).astype('i4')]),n>=6)
    return np.column_stack(keys),np.column_stack(valid)

def build_reference():
    root=P/'cache/mined';d=P/'signature';d.mkdir(exist_ok=True)
    x=read(root,'X');s=read(root,'s');day=read(root,'day');lab=read(root,'y');n=len(x)
    if (d/'ready.json').exists() and all((d/f'view{j:02}.npz').exists() for j in range(36)):return
    if not (d/'key_ready.json').exists() or not (d/'keys.npy').exists():
        store={}
        for lo in range(0,n,8192):
            sl=slice(lo,min(n,lo+8192));keys,valid=signature(x[sl],s[sl]);keys[~valid]=0
            save_block(store,d,'keys',lo,keys,n)
        store['keys'].flush();dump(d/'key_ready.json',dict(rows=n,views=keys.shape[1]))
    keys=read(d,'keys');middle=np.median(day[::11]);half=(day>middle).astype('u1')
    for j in range(keys.shape[1]):
        dest=d/f'view{j:02}.npz'
        if dest.exists():continue
        k=np.array(keys[:,j]);ok=k!=0;y=lab[ok].astype('i4');dates=day[ok];split=half[ok];k=k[ok]
        ord=np.argsort(k,kind='stable');sk=k[ord];beg=np.r_[0,np.flatnonzero(sk[:-1]!=sk[1:])+1];end=np.r_[beg[1:],len(sk)]
        keep=end-beg>=4
        # Ignore groups occurring only on one day. Validation and test continue
        # to include such flows; they simply receive zero retrieval evidence.
        keep &= np.maximum.reduceat(dates[ord],beg)>np.minimum.reduceat(dates[ord],beg)
        groups=np.cumsum(keep)-1;rep=np.repeat(groups,end-beg);accept=np.repeat(keep,end-beg)
        keys_out=sk[beg[keep]];g=rep[accept];lab_ord=y[ord][accept];half_ord=split[ord][accept]
        combined=g.astype('i8')*106+lab_ord*2+half_ord
        idx,cnt=np.unique(combined,return_counts=True);ii=idx//106;c=(idx%106)//2;era=idx%2
        # Compact count rows: full class counts are stored only for the top four
        # services per signature. Store period-specific support for these four.
        pair,inv=np.unique(ii*53+c,return_inverse=True);sums=np.bincount(inv,weights=cnt).astype('i4')
        grp=pair//53;cls=pair%53
        ranked=np.lexsort((cls,-sums,grp));gg=grp[ranked]
        begin=np.r_[0,np.flatnonzero(gg[:-1]!=gg[1:])+1];rank=np.arange(len(gg))-np.repeat(begin,np.diff(np.r_[begin,len(gg)]))
        top=rank<4;entries=ranked[top];pl=rank[top]
        labels=np.full((len(keys_out),4),255,'u1');early=np.zeros(labels.shape,'u4');late=early.copy()
        ec=np.bincount(inv,weights=np.where(era==0,cnt,0),minlength=len(pair)).astype('u4')
        lc=np.bincount(inv,weights=np.where(era==1,cnt,0),minlength=len(pair)).astype('u4')
        labels[grp[entries],pl]=cls[entries];early[grp[entries],pl]=ec[entries];late[grp[entries],pl]=lc[entries]
        total=(end-beg)[keep].astype('u4')
        np.savez(dest,key=keys_out,label=labels,early=early,late=late,n=total)
        print('signature',j,len(keys_out),int(total.sum()),flush=True)
    dump(d/'ready.json',dict(rows=n,views=keys.shape[1],reference='M training fold only; distinct dates >=2'))

if __name__=='__main__':
    with threadpool_limits(limits=2):build_reference()
