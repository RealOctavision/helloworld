"""Matched effect estimates against same-data architectural and distillation controls."""
from shared import *
import csv
def hist(y,p,day,n):
    base=day*53
    tp=np.bincount((base+y)[y==p],minlength=n*53).reshape(n,53)
    denom=np.bincount(base+y,minlength=n*53).reshape(n,53)+np.bincount(base+p,minlength=n*53).reshape(n,53)
    return tp,denom
def sample(hist,draw):
    tp,de=hist;t=draw@tp;b=draw@de;return np.column_stack([2*t.sum(1)/b.sum(1),(2*t/np.maximum(b,1)).mean(1)])
def run(part,who):
    if part=='blind':assert (P/'final_lock.json').exists()
    root=P/'cache'/part;result=P/'scores'/part;y=read(root,'y').astype('i4')
    dy=read(folder('test'),'day') if part=='test' else read(root,'day');days,ix=np.unique(dy,return_inverse=True)
    n=len(days);draw=np.vstack([np.ones(n),np.random.default_rng(723593).multinomial(n,np.full(n,1/n),size=1500)])
    ref=read(root,who+'_pred');rr=sample(hist(y,ref,ix,n),draw);out=[]
    for f in sorted(result.glob('*.json')):
        split=f.stem;predpath=root/(split+'_pred.npy')
        if not predpath.exists():continue
        p=np.load(predpath,mmap_mode='r');q=sample(hist(y,p,ix,n),draw);diff=100*(rr-q);interval=np.quantile(diff[1:],[.025,.975],axis=0)
        out.append(dict(model=who,control=split,accuracy_delta_pp=diff[0,0],accuracy_lo_pp=interval[0,0],accuracy_hi_pp=interval[1,0],
            macro_f1_delta_pp=diff[0,1],macro_f1_lo_pp=interval[0,1],macro_f1_hi_pp=interval[1,1],
            corrected=int(((ref==y)&(p!=y)).sum()),broken=int(((ref!=y)&(p==y)).sum())))
    with (result/(who+'_paired_controls.csv')).open('w',encoding='utf-8-sig',newline='') as fd:
        writer=csv.DictWriter(fd,fieldnames=out[0]);writer.writeheader();writer.writerows(out)
if __name__=='__main__':
    with threadpool_limits(limits=2):run(*sys.argv[1:])
