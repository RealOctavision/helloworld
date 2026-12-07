"""Few labels + signature groups, no retraining. Labels are drawn only from the first 7 days of the target month;
evaluation is on the remaining days. Budget B is spent k labels per group on the largest week-1 groups.
Group prior = (label counts + a0 * EM estimate) / (k + a0); flows in unlabelled groups keep the label-free group-EM result."""
import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np, json, adapt as A
from explore import load
C=A.C; H=A.H; K=20; out={}
norm=lambda p:p/p.sum(1,keepdims=True)
for month,target in [(202501,202504),(202407,202410),(202503,202504)]:
    ev=dict(np.load(C/f'prepared/eval_{target}.npz')); val=dict(np.load(C/f'prepared/val_{month}.npz')); g=A.groups(ev['X'],ev['qp']); y=ev['y']; d=np.unique(ev['day'],return_inverse=True)[1]
    w1=d<7; te=~w1; G=g.max()+1; n1=np.bincount(g[w1],minlength=G); order=np.argsort(-n1); idx1=np.flatnonzero(w1); srt=idx1[np.argsort(g[idx1],kind='stable')]; starts=np.r_[0,np.cumsum(n1)]
    f=lambda q:A.macro_f1(y[te],q[te].argmax(1))[0]; res={}
    for seed in range(801,806):
        prod=norm(load(month,seed,'raw',val)*load(month,seed,'drop_long',val)); pr=load(month,seed,'raw',val); qem=A.em_group(prod,g); S=np.zeros((G,K)); np.add.at(S,g,qem); est=(S+1e-3)/(S.sum(1,keepdims=True)+K*1e-3)
        res.setdefault('raw',[]).append(f(pr)); res.setdefault('label-free group-EM',[]).append(f(qem))
        cm=np.zeros((G,K)); np.add.at(cm,(g[te],y[te]),1); res.setdefault('oracle group mix',[]).append(f(prod*((cm+est)/(cm.sum(1,keepdims=True)+1))[g]))
        for B in (200,500,1000,2000,4000):
            for k in (5,10,20):
                rng=np.random.default_rng(seed*1000+B+k); lab=np.zeros((G,K)); used=0
                for gi in order:
                    if used>=B or n1[gi]==0: break
                    mem=srt[starts[gi]:starts[gi+1]]; pick=rng.choice(mem,min(k,len(mem),B-used),replace=False); np.add.at(lab[gi],y[pick],1); used+=len(pick)
                has=lab.sum(1)>0; pi=(lab+2.0*est)/(lab.sum(1,keepdims=True)+2.0); q=np.where(has[g][:,None],prod*pi[g],qem)
                res.setdefault(f'B={B} k={k}',[]).append(f(q)); res.setdefault(f'cov B={B} k={k}',[]).append(float(has[g][te].mean()*100))
    out[f'{month}->{target}']={k:float(np.mean(v)) for k,v in res.items()}
    print(f'== {month}->{target} (test = days 8+)'); print('  ',{k:round(v,2) for k,v in out[f"{month}->{target}"].items() if not k.startswith('B=') and not k.startswith('cov')})
    for B in (200,500,1000,2000,4000): print(f'   B={B:5d}: '+'  '.join(f'k={k}: {out[f"{month}->{target}"][f"B={B} k={k}"]:.2f} (cov {out[f"{month}->{target}"][f"cov B={B} k={k}"]:.0f}%)' for k in (5,10,20)))
(H/'fewlabel.json').write_text(json.dumps(out,indent=1))
