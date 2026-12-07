import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np, json, adapt as A
C=A.C; H=A.H; K=20
def load(month,seed,arm,val):
    L=np.load(H/f'logits/{month}_{seed}_{arm}.npz'); T=A.fit_temperature(L['val'].astype(np.float64),val['y']); return A.softmax(L['eval'].astype(np.float64)/T)
def group_mean(p,g,alpha=10.0):
    G=g.max()+1; n=np.bincount(g,minlength=G); S=np.zeros((G,K)); np.add.at(S,g,p); return (S+alpha*p.mean(0))/(n[:,None]+alpha)
def variants(pr,pa,g,y):
    f=lambda q:A.macro_f1(y,q.argmax(1))[0]; prod=pr*pa; prod/=prod.sum(1,keepdims=True); G=g.max()+1; n=np.bincount(g,minlength=G)
    cm=np.zeros((G,K)); np.add.at(cm,(g,y),1); glob=np.bincount(y,minlength=K)/len(y); orc=(cm+glob)/(n[:,None]+1)
    return {'raw':f(pr),'A(drop_long)':f(pa),'ensemble raw×A':f(prod),'global_em(raw)':f(A.em_global(pr)[0]),
            'group_em(raw)':f(A.em_group(pr,g)),'group_em(A)':f(A.em_group(pa,g)),'group_em(raw×A)':f(A.em_group(prod,g)),
            'raw × groupmean(A)':f(pr*group_mean(pa,g)[g]),'raw×A × groupmean(A)':f(prod*group_mean(pa,g)[g]),'raw×A × groupmean(raw×A)':f(prod*group_mean(prod,g)[g]),
            'oracle group prior × raw':f(pr*orc[g]),'oracle group prior × raw×A':f(prod*orc[g])}
if __name__=='__main__':
    month,target=int(sys.argv[1]),int(sys.argv[2]); ev=dict(np.load(C/f'prepared/eval_{target}.npz')); val=dict(np.load(C/f'prepared/val_{month}.npz')); g=A.groups(ev['X'],ev['qp']); y=ev['y']; res=[]
    for seed in range(801,806):
        res.append(variants(load(month,seed,'raw',val),load(month,seed,'drop_long',val),g,y))
    out={k:{'mean':float(np.mean([r[k] for r in res])),'per_seed':[r[k] for r in res],'delta_vs_raw':float(np.mean([r[k]-r['raw'] for r in res])),'wins':int(sum(r[k]>r['raw'] for r in res))} for k in res[0]}
    (H/f'explore_{month}_{target}.json').write_text(json.dumps(out,ensure_ascii=False,indent=1))
    for k,v in out.items(): print(f"{k:28s} {v['mean']:6.2f}  Δ{v['delta_vs_raw']:+6.2f}  {v['wins']}/5")
