"""Learn conditional class evidence for local packet sequences on original training rows only."""
from pathlib import Path
import hashlib,json
import numpy as np
HERE=Path(__file__).resolve().parent
DATA=HERE.parent/"2026-11-18_final_headtohead"
CACHE=HERE/"cache"
BITS=19
MASK=(1<<BITS)-1
C=53
def signed(x):
    return (x[:,1]*x[:,2]).astype("i4")
def pattern(x):
    h=np.full(len(x),14695981039346656037,dtype="u8")
    for col in signed(x).T:h=(h^(col+1500).astype("u8"))*np.uint64(1099511628211)
    return h
def views(x):
    raw=signed(x)
    yield raw,1
    # Remove small packets before forming n-grams so their insertion does not destroy matches.
    for threshold,quant in [(96,4),(256,16)]:
        keep=np.abs(raw)>=threshold
        rank=np.cumsum(keep,axis=1)-1
        row,col=np.nonzero(keep)
        out=np.zeros_like(raw)
        v=raw[row,col]
        out[row,rank[row,col]]=np.sign(v)*(1+np.abs(v)//quant)
        yield out,quant
def tokens(x):
    for view,(seq,q) in enumerate(views(x)):
        group=[]
        for width in (2,4):
            for pos in (0,2,4,6,9,13,18,23):
                key=np.full(len(seq), (view*341+width*31+pos+107),dtype="u8")
                for col in seq[:,pos:pos+width].T:
                    key=(key^((col+1600).astype('u8')))*np.uint64(1099511628211)
                key ^= key>>np.uint64(31)
                key *= np.uint64(0x9e3779b97f4a7c15)
                key ^= key>>np.uint64(32)
                group.append(((key & np.uint64(MASK)).astype('i4'),seq[:,pos+width-1]!=0))
        yield group
def fit():
    x=np.load(DATA/'train/X.npy',mmap_mode='r'); y=np.load(DATA/'train/y.npy',mmap_mode='r')
    rng=np.random.default_rng(3519)
    # Stratified reference independent of rows training the combiner; exclude whole signed patterns.
    train_ix=np.load(CACHE/'train/ix.npy')
    omit=np.unique(np.concatenate([pattern(x[train_ix[i:i+8192]]) for i in range(0,len(train_ix),8192)]))
    ix=np.sort(rng.choice(len(x),min(2200000,len(x)),replace=False))
    table=np.zeros((MASK+1,C),dtype="u4");prior=np.zeros(C,'i8');n=0
    for lo in range(0,len(ix),8192):
        idx=ix[lo:lo+8192];xx=x[idx];ok=~np.isin(pattern(xx),omit);xx=xx[ok];yy=y[idx][ok]
        prior+=np.bincount(yy,minlength=C);n+=len(yy)
        for group in tokens(xx):
            for key,on in group:
                np.add.at(table,(key[on],yy[on]),1)
    np.save(CACHE/'table.npy',table);np.save(CACHE/'prior.npy',prior)
    (CACHE/'motif_ready.json').write_text(json.dumps(dict(reference_rows=n,excluded_training_patterns=len(omit),bits=BITS)))
    print("reference rows",n,flush=True)
def evidence(x,table,prior):
    # Smoothed log likelihood ratios; a token with no supporting rows has zero evidence.
    outputs=[]
    for group in tokens(x):
        out=np.zeros((len(x),C),'f4'); den=np.zeros(len(x),'f4')
        for key,on in group:
            counts=table[key].astype('f4');n=counts.sum(1,keepdims=True)
            weight=on*n[:,0]/(n[:,0]+20)
            logratio=np.log1p(counts/(8*prior))-np.log1p(n/8)
            out+=logratio*weight[:,None];den+=weight
        outputs.append(out/np.maximum(den[:,None],1))
    return np.stack(outputs,1)
def build_views(part):
    x=np.load(DATA/part/'X.npy',mmap_mode='r')
    ids=np.load(CACHE/part/'ix.npy') if (CACHE/part/'ix.npy').exists() else None
    if ids is None:return
    table=np.load(CACHE/'table.npy',mmap_mode='r');pr=np.load(CACHE/'prior.npy').astype('f4');pr/=pr.sum()
    out=np.lib.format.open_memmap(CACHE/part/'motif.npy',mode="w+",dtype='f4',shape=(len(ids),3,C))
    for i in range(0,len(ids),2048):out[i:i+2048]=evidence(x[ids[i:i+2048]],table,pr)
    out.flush();print(part,"motifs",len(ids),flush=True)
if __name__=='__main__':
    import sys
    for stage in sys.argv[1:]:
        if stage=='fit':fit()
        else:build_views(stage)
