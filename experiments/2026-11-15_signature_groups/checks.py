"""Stress checks for the frozen recipe: group-EM on the product of the raw-view and handshake-removed-view CNN posteriors."""
import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np, json, adapt as A
from explore import load
C=A.C; H=A.H; K=20
CLS=json.loads((H.parents[0]/'2026-10-30_midterm_restart/config.json').read_text())['cohorts']['google_included20']['classes']
def t95(d):
    d=np.array(d); m=d.mean(); s=d.std(ddof=1)/np.sqrt(len(d)); return float(m),float(m-2.776*s),float(m+2.776*s)
def norm(p): return p/p.sum(1,keepdims=True)
out={}
for month,target in [(202501,202504),(202407,202410),(202503,202504)]:
    ev=dict(np.load(C/f'prepared/eval_{target}.npz')); val=dict(np.load(C/f'prepared/val_{month}.npz')); g=A.groups(ev['X'],ev['qp']); y=ev['y']; day=ev['day']
    week=(np.unique(day,return_inverse=True)[1]//7)
    f=lambda q:A.macro_f1(y,q.argmax(1))[0]; acc=lambda q:float((q.argmax(1)==y).mean()*100)
    PR={s:load(month,s,'raw',val) for s in range(801,806)}; PA={s:load(month,s,'drop_long',val) for s in range(801,806)}
    R={k:[] for k in ['raw','method','two_raw_seeds','two_raw_seeds+group','daily','weekly','alpha1','alpha100','acc_raw','acc_method']}; cls=[]
    for s in range(801,806):
        pr,pa=PR[s],PA[s]; prod=norm(pr*pa); q=A.em_group(prod,g); pr2=norm(pr*PR[801+(s-800)%5])
        R['raw'].append(f(pr)); R['method'].append(f(q)); R['acc_raw'].append(acc(pr)); R['acc_method'].append(acc(q))
        R['two_raw_seeds'].append(f(pr2)); R['two_raw_seeds+group'].append(f(A.em_group(pr2,g)))
        R['alpha1'].append(f(A.em_group(prod,g,1.0))); R['alpha100'].append(f(A.em_group(prod,g,100.0)))
        for name,part in [('daily',np.unique(day,return_inverse=True)[1]),('weekly',week)]:
            qq=np.zeros_like(prod)
            for b in np.unique(part):
                m=part==b; gb=np.unique(g[m],return_inverse=True)[1]; qq[m]=A.em_group(prod[m],gb)
            R[name].append(f(qq))
        cls.append(A.macro_f1(y,q.argmax(1))[1]-A.macro_f1(y,pr.argmax(1))[1])
    d=lambda k:t95([a-b for a,b in zip(R[k],R['raw'])])
    out[f'{month}->{target}']={'means':{k:float(np.mean(v)) for k,v in R.items()},'delta_ci':{k:d(k) for k in ['method','two_raw_seeds','two_raw_seeds+group','daily','weekly','alpha1','alpha100']},
        'per_class_delta':{CLS[c]:float(np.mean(cls,0)[c]*100) for c in range(K)},'support':np.bincount(y,minlength=K).tolist()}
    print(f'== {month}->{target}  raw {np.mean(R["raw"]):.2f}  acc {np.mean(R["acc_raw"]):.2f} -> {np.mean(R["acc_method"]):.2f}')
    for k,(m,lo,hi) in out[f'{month}->{target}']['delta_ci'].items(): print(f'   {k:22s} Δ{m:+6.2f}  95% [{lo:+.2f}, {hi:+.2f}]')
    pc=out[f'{month}->{target}']['per_class_delta']; print('   biggest losses:',[(k,round(v,1)) for k,v in sorted(pc.items(),key=lambda x:x[1])[:4]],' gains:',[(k,round(v,1)) for k,v in sorted(pc.items(),key=lambda x:-x[1])[:4]])
(H/'checks.json').write_text(json.dumps(out,ensure_ascii=False,indent=1))
