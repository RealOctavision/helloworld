"""Visible packet and flow landmarks shared by the diagnostic and mobile classifiers."""
import numpy as np

def landmarks(x,s):
    d=x[:,1];size=x[:,2].astype('f4');active=d!=0;time=np.cumsum(x[:,0],axis=1)
    cols=[];names=[]
    def show(k,v):names.append(k);cols.append(v)
    show('관측 패킷 수',active.sum(1));show('송신 패킷 수',(d==1).sum(1));show('수신 패킷 수',(d==-1).sum(1))
    for idx,label in enumerate(['전체 송신 바이트','전체 수신 바이트','전체 송신 패킷 수','전체 수신 패킷 수']):show(label,s[:,idx])
    show('전체 지속 시간',s[:,20]);show('관측한 송신 바이트 비율',((d==1)*size).sum(1)/np.maximum(1,size.sum(1)))
    basic=len(cols)
    for lim in (0,95,383):
        for sign,side in [(1,'송신'),(-1,'수신')]:
            use=(d==sign)&(size>lim);order=np.argsort(~use,axis=1,kind='stable');n=use.sum(1);r=np.arange(len(x))
            others=np.cumsum((d==-sign)&(size>lim),axis=1)
            for k,ordinal in [(0,'첫'),(1,'두 번째'),(2,'세 번째'),(3,'네 번째'),(-1,'마지막'),(-2,'끝에서 두 번째')]:
                col=np.full(len(n),k) if k>=0 else np.maximum(0,n+k);ok=n>k if k>=0 else n>=-k;at=order[r,col]
                stem=f'{lim}바이트 초과 {ordinal} {side} 패킷'
                show(stem+' 크기',np.where(ok,size[r,at],-1))
                show(stem+' 전 반대 방향 패킷 수',np.where(ok,others[r,at],-1))
                show(stem+' 도착까지의 ms',np.where(ok,time[r,at],-1))
    return np.column_stack(cols).astype('f4'),names,basic

def ascending(x):
    out=x.copy();direction=x[:,1];size=x[:,2];pos=np.arange(x.shape[2])[None,:]
    for side in (-1,1):
        use=direction==side;seq=np.argsort(~use,axis=1,kind='stable')
        order=np.argsort(np.where(use,size,np.inf),axis=1,kind='stable')
        r,col=np.nonzero(pos<use.sum(1)[:,None])
        out[r,2,seq[r,col]]=size[r,order[r,col]]
    return out
