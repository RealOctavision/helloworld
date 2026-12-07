"""Exact per-class smallest priorities with an adaptive upper bound."""
import numpy as np
from rows import META,FIELDS,EXTRA,priority,canonical,group_hash,split,matrix

class Additions:
    def __init__(self):
        self.need=np.array(META["support"])-META["old_support"]
        self.limit=np.where(self.need>0,1.,-1.)
        self.parts=[[] for _ in self.need]
        self.count=np.zeros_like(self.need)

    def trim(self,c):
        data={k:np.concatenate([r[k] for r in self.parts[c]]) for k in self.parts[c][0]}
        n=self.need[c]
        if len(data["id"])>n:
            ix=np.argpartition(data["pr"],n-1)[:n];data={k:v[ix] for k,v in data.items()}
        if len(data["id"])==n:self.limit[c]=data["pr"].max()
        self.parts[c]=[data];self.count[c]=len(data["id"])

    def add(self,r,old):
        y=r["APP"];pr=priority(r["ID"]);choose=(~old)&(pr<=self.limit[y])
        if not choose.any():return
        rr=r[choose];x=canonical(rr["PPI"]);use=split(group_hash(x))==0
        if not use.any():return
        rr=rr[use];xx=x[use];pp=pr[choose][use];yy=rr["APP"]
        data=dict(X=xx,id=rr["ID"].astype("i8"),y=yy.astype("i2"),s=matrix(rr,FIELDS),extra=matrix(rr,EXTRA),pr=pp)
        for c in np.unique(yy):
            m=yy==c
            self.parts[c].append({k:v[m] for k,v in data.items()})
            self.count[c]+=m.sum()
            if self.count[c]>self.need[c]+max(2048,self.need[c]//2):self.trim(c)

    def finish(self):
        for c in np.flatnonzero(self.need):self.trim(c)
        assert np.array_equal(self.count,self.need),(self.count-self.need).tolist()
        groups=[p[0] for p in self.parts if p]
        data={k:np.concatenate([r[k] for r in groups]) for k in groups[0]}
        ix=np.argsort(data.pop("pr"),kind="stable")
        return {k:v[ix] for k,v in data.items()}
