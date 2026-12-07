"""Why are some services weak? Single teacher CNN (no IPT), full selection 918,341 flows. No test split.

Per class: error direction, main confuser, how separable the pair is when frequencies are ignored,
frequency ratio, training rows, exact-input conflicts, observed length, month spread.
"""
import sys,json,csv
from pathlib import Path
import numpy as np
OUT=Path(__file__).resolve().parent;BASE=OUT.parent/'2026-11-15_overnight53_local';DATA=BASE/'data';C=53
RUN='public_trainbn_mlp_medium30k_no_ipt_s815'
classes=json.loads((DATA/'manifest.json').read_text())['classes']
ix=np.load(DATA/'selection_indices.npy');y=np.array(np.load(DATA/'y.npy',mmap_mode='r')[ix]).astype('i8')
month=np.array(np.load(DATA/'month.npy',mmap_mode='r')[ix]);X=np.array(np.load(DATA/'X.npy',mmap_mode='r')[ix])
Z=np.load(BASE/'full_selection'/RUN/'logits.npy').astype('f4');pred=np.load(BASE/'full_selection'/RUN/'predictions.npy').astype('i8')
mm=json.loads((BASE/'medium/manifest.json').read_text());pop=np.array(mm['train_support']);trainrows=np.minimum(pop,30000)
cm=np.bincount(y*C+pred,minlength=C*C).reshape(C,C);sup=cm.sum(1);tp=cm.diagonal()
P=tp/np.maximum(cm.sum(0),1);R=tp/np.maximum(sup,1);F=2*tp/np.maximum(sup+cm.sum(0),1);print('macro F1',round(100*F.mean(),2))
rawpred=Z.argmax(1);rawR=np.array([(rawpred[y==c]==c).mean() for c in range(C)])     # recall with no frequency correction

def auc(a,b):      # P(score of a random positive > score of a random negative)
    s=np.concatenate([a,b]);r=np.argsort(np.argsort(s,kind='stable'),kind='stable')+1.
    return (r[:len(a)].sum()-len(a)*(len(a)+1)/2)/(len(a)*len(b))
# exact no-IPT input shared with another label (within selection)
key=np.ascontiguousarray(X[:,1:3].reshape(len(X),-1));_,inv=np.unique(key.view([('',key.dtype)]*key.shape[1]).ravel(),return_inverse=True);inv=inv.ravel()
lo=np.full(inv.max()+1,C);hi=np.full(inv.max()+1,-1);np.minimum.at(lo,inv,y);np.maximum.at(hi,inv,y);conflict=(lo!=hi)[inv]
length=(X[:,1]!=0).sum(1)
rows=[]
for c in range(C):
    miss=cm[c].copy();miss[c]=0;fp=cm[:,c].copy();fp[c]=0;k=int(np.argmax(miss+fp))
    a=y==c;b=y==k;d=Z[:,c]-Z[:,k]
    mf=[]
    for m in np.unique(month):
        s=month==m;t=(a&s&(pred==c)).sum();den=(a&s).sum()+(s&(pred==c)).sum();mf.append(2*t/max(den,1))
    rows.append(dict(service=classes[c],support=int(sup[c]),population_train=int(pop[c]),train_rows=int(trainrows[c]),
        f1=100*F[c],precision=100*P[c],recall=100*R[c],recall_no_frequency_correction=100*rawR[c],
        confuser=classes[k],confuser_support_ratio=sup[k]/sup[c],missed_to_confuser_pct_of_class=100*cm[c,k]/sup[c],
        false_positives_from_confuser=int(cm[k,c]),confuser_rate_into_class_pct=100*cm[k,c]/sup[k],
        fp_total=int(fp.sum()),fp_from_confuser_share=100*cm[k,c]/max(fp.sum(),1),
        pair_auc=100*auc(d[a],d[b]),conflict_input_pct=100*conflict[a].mean(),median_length=float(np.median(length[a])),
        short_le15_pct=100*(length[a]<=15).mean(),recall_len_le15=100*(pred[a&(length<=15)]==c).mean() if (a&(length<=15)).any() else float('nan'),
        recall_len_30=100*(pred[a&(length==30)]==c).mean() if (a&(length==30)).any() else float('nan'),
        month_f1_min=100*min(mf),month_f1_max=100*max(mf)))
with (OUT/'weak_services.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
order=np.argsort(F)
def show(r):
    print(f"{r['service']:<20} n={r['support']:>6} train={r['train_rows']:>5} F1={r['f1']:5.1f} P={r['precision']:5.1f} R={r['recall']:5.1f} rawR={r['recall_no_frequency_correction']:5.1f} | vs {r['confuser']:<20} x{r['confuser_support_ratio']:7.1f} AUC={r['pair_auc']:5.1f} miss→={r['missed_to_confuser_pct_of_class']:4.1f}% FP←={r['false_positives_from_confuser']:>5}({r['confuser_rate_into_class_pct']:.2f}% of it, {r['fp_from_confuser_share']:.0f}% of FP) | conflict={r['conflict_input_pct']:4.1f}% len~{r['median_length']:.0f} short={r['short_le15_pct']:.0f}% R(≤15)={r['recall_len_le15']:.0f} R(30)={r['recall_len_30']:.0f} | month F1 {r['month_f1_min']:.0f}–{r['month_f1_max']:.0f}")
print('--- weakest 10');[show(rows[c]) for c in order[:10]]
print('--- strongest 5');[show(rows[c]) for c in order[-5:]]
def spearman(u,v):
    ru=np.argsort(np.argsort(u));rv=np.argsort(np.argsort(v));return float(np.corrcoef(ru,rv)[0,1])
G=lambda k:np.array([r[k] for r in rows])
for k in ['support','train_rows','pair_auc','conflict_input_pct','median_length','confuser_support_ratio','recall_no_frequency_correction']:
    print('spearman F1 vs',k,round(spearman(F,G(k)),2))
# second and third confusers of the weakest classes
for c in order[:7]:
    miss=cm[c].copy();miss[c]=0;fp=cm[:,c].copy();fp[c]=0
    print(classes[c],'missed as',[(classes[j],int(miss[j])) for j in np.argsort(-miss)[:4]],'| FP from',[(classes[j],int(fp[j])) for j in np.argsort(-fp)[:4]])
