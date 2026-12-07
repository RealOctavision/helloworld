"""Rebuild exact frozen scores on the independent M-confirmation sample."""
from shared import *
from metadata import CONF
def run():
    d=P/'cache/confirm';ix=read(d,'ix');extra=read(d,'extra');n=len(ix)
    x,s,y=[read(CONF,k) for k in ('X','s','y')];m=ApplicationClassifier();stores={}
    for lo in range(0,n,512):
        take=ix[lo:lo+512];xx=x[take].astype('f4');ss=s[take];e=extra[lo:lo+512]
        z,v,nn=m.components(xx,ss,e)
        _,soft=target_scores(z,v,nn,shape_features(xx,ss,e),m)
        for k,a in [('score',soft),('z',z),('v',v),('y',y[take])]:
            save_block(stores,d,k,lo,a,n)
    for v in stores.values():v.flush()
    dump(d/'ready.json',dict(rows=n))
if __name__=='__main__':
    setup(2)
    with threadpool_limits(limits=2):run()
