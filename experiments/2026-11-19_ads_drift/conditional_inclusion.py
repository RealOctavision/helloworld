"""Estimate calibration-sample inclusion odds after conditioning on the actual rival services."""
from shared import P,read,np
from sequence import source
def strata(top,base,length):
    pair=np.minimum(top[:,0],top[:,1])*53+np.maximum(top[:,0],top[:,1])
    return ((pair*5+np.digitize(-base[:,1],[.6,1.5,3.0,5.5]))*3+np.where(length<20,0,np.where(length<30,1,2))).astype('i4')
def make(part):
    root=P/'cache'/part;z=read(root,'score');ys=read(root,'y');idx,x=(None,read(root,'X')) if (root/'X.npy').is_file() else source(part)[:2];bins=[]
    for j in range(0,len(z),8192):
        sl=slice(j,j+8192);a=z[sl];t=np.argsort(-a,axis=1,kind='stable')[:,:2];b=np.take_along_axis(a,t,1);b-=b[:,:1]
        xx=x[sl if idx is None else idx[sl]];bins.append(strata(t,b,(xx[:,1]!=0).sum(1)))
    return np.concatenate(bins),ys
def offsets(rr,top,natural,tau):
    a,y=make('fresh_calibration');b,ry=make('spare')
    counts=np.bincount(y,minlength=53);rc=np.bincount(ry,minlength=53);rweight=len(y)*natural/np.maximum(1,rc)
    n=53*53*5*3*53;f=np.bincount(a*53+y, minlength=n).reshape(-1,53)
    ref=np.bincount(b*53+ry,weights=rweight[ry],minlength=n).reshape(-1,53)
    global_ratio=counts/len(y)/natural
    ratio=(f+tau*global_ratio)/(ref+tau)
    return np.log(np.maximum(1.e-8,ratio[a[rr,None],top])).astype('f4')
