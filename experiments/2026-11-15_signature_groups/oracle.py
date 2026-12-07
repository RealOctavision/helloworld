import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np, adapt as A
C=A.C; H=A.H
ev=dict(np.load(C/'prepared/eval_202504.npz')); val=dict(np.load(C/'prepared/val_202501.npz')); L=np.load(H/'logits/202501_801_raw.npz'); g=A.groups(ev['X'],ev['qp']); y=ev['y']; K=20
T=A.fit_temperature(L['val'].astype(np.float64),val['y']); p=A.softmax(L['eval'].astype(np.float64)/T); G=g.max()+1; n=np.bincount(g,minlength=G)
print('raw',round(A.macro_f1(y,p.argmax(1))[0],2))
# oracle: true group composition as prior
cm=np.zeros((G,K)); np.add.at(cm,(g,y),1); glob=np.bincount(y,minlength=K)/len(y)
for a in (1,10):
    pi=(cm+a*glob)/(n[:,None]+a); q=p*pi[g]; print('oracle group prior alpha',a,round(A.macro_f1(y,q.argmax(1))[0],2), 'prior-only',round(A.macro_f1(y,pi[g].argmax(1))[0],2))
q=p*glob; print('oracle global prior',round(A.macro_f1(y,q.argmax(1))[0],2))
# few labels: budget B, spend on largest groups, k labels per group (random flows within group)
rng=np.random.default_rng(0); order=np.argsort(-n); idx_by_g=[None]*G
srt=np.argsort(g,kind='stable'); starts=np.r_[0,np.cumsum(n)]
for B in (200,500,1000,2000,4000):
    for k in (1,3,5):
        res=[]
        for rep in range(3):
            rng=np.random.default_rng(rep); lab=np.zeros((G,K)); used=0
            for gi in order:
                if used+k>B: break
                mem=srt[starts[gi]:starts[gi+1]]; pick=rng.choice(mem,min(k,len(mem)),replace=False); np.add.at(lab[gi],y[pick],1); used+=len(pick)
            # prior for labelled groups: label counts + smoothing with model-estimated group posterior mass; others: EM estimate
            qem=A.em_group(p,g,10.0); S=np.zeros((G,K)); np.add.at(S,g,qem); est=S/np.maximum(n[:,None],1)
            has=lab.sum(1)>0; pi=np.where(has[:,None],(lab+0.5*est)/(lab.sum(1,keepdims=True)+0.5),est)
            q=np.where(has[g][:,None],p*pi[g],qem); res.append(A.macro_f1(y,q.argmax(1))[0]); cov=n[has].sum()/len(y)
        print(f'budget {B:5d} k={k}: macroF1 {np.mean(res):.2f} (labelled groups cover {cov*100:.0f}% of flows)')
