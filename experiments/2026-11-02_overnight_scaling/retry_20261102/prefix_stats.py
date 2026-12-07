"""37 exporter-inspired summaries of the canonical stored first30 PPI only.

Histogram bins follow CESNET ipfixprobe ee200bce source: <16,16..31,...,
512..1023,>=1024. Direction-specific IPT skips each direction's first packet.
Canonical SIZE/IPT clipping has already happened; export-time sub-ms times and
packets31+ cannot be recovered. This is not bit-exact exporter reconstruction.
"""
import numpy as np

def prefix_statistics(x):
    x=np.asarray(x);valid=x[:,1]!=0;dr=x[:,1];sz=x[:,2].astype('float64')
    n=valid.sum(1);byte=(sz*valid).sum(1);rev=dr==-1;tm=np.cumsum(x[:,0].astype('float64'),axis=1)
    def safe(a,b):return np.divide(a,b,out=np.zeros_like(a,dtype=float),where=b>0)
    duration=np.max(np.where(valid,tm,0),axis=1)/1000
    cols=[np.log1p(n),np.log1p(byte),np.log1p(duration),safe(rev.sum(1),n),safe((sz*rev).sum(1),byte)]
    hist=[];edges=np.array([16,32,64,128,256,512,1024])
    for direction in [1,-1]:
        mask=(dr==direction)&valid;bins=np.searchsorted(edges,sz,side='right');den=mask.sum(1)
        hist.extend(safe(((bins==b)&mask).sum(1),den) for b in range(8))
    for direction in [1,-1]:
        mask=(dr==direction)&valid;previous=np.zeros(len(x));seen=np.zeros(len(x),bool);counts=np.zeros((len(x),8));rows=np.arange(len(x))
        for j in range(30):
            m=mask[:,j];included=m&seen;gap=np.maximum(tm[:,j]-previous,0)
            bins=np.searchsorted(edges,gap,side='right');counts[rows[included],bins[included]]+=1
            previous=np.where(m,tm[:,j],previous);seen|=m
        den=counts.sum(1);hist.extend(safe(counts[:,b],den) for b in range(8))
    result=np.column_stack(cols+hist).astype('float32')
    assert result.shape==(len(x),37) and np.isfinite(result).all()
    return result

if __name__=='__main__':
    x=np.zeros((2,3,30),dtype='int32');x[0,:,:4]=[[0,8,8,1024],[1,-1,1,-1],[15,16,1023,1024]]
    a=prefix_statistics(x)
    assert np.allclose(a[0,5:13],[.5,0,0,0,0,0,.5,0])
    assert np.allclose(a[0,13:21],[0,.5,0,0,0,0,0,.5])
    assert a[0,22]==1 and a[0,36]==1 # forward gap16, reverse gap1032
    assert np.all(a[1]==0)
    print('prefix37 boundary / per-direction IPT / empty-flow checks passed')
