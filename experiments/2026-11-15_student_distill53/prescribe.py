"""Which remedy helps which weak service? Second-stage verifier on top of the frozen teacher CNN (no IPT).

For a target service c: candidates = flows where c is among the teacher's two best classes.
A small tree model, trained on calibration candidates at their natural frequency, decides "really c?".
Flows it rejects go to the teacher's best other class. Threshold from 5-fold out-of-fold calibration
predictions. Selection labels are used for scoring only; the test split is never read.

Feature sets (what the verifier may look at):
  scores      teacher scores only                      -> pure re-decision at natural frequency
  first30     + sizes/directions of the first 30       -> same information as the CNN
  +time       + inter-arrival times of the first 30
  +flow       + whole-flow statistics (bytes, packets, duration, size/time histograms) - needs the flow to end
  +time+flow  both
  +network    first30 + destination network number (ASN) - where the server is, not how the flow behaves
"""
import json,csv,sys
from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier as HGB
from sklearn.model_selection import StratifiedKFold
OUT=Path(__file__).resolve().parent;BASE=OUT.parent/'2026-11-15_overnight53_local';DATA=BASE/'data';C=53
RUN='public_trainbn_mlp_medium30k_no_ipt_s815'
classes=json.loads((DATA/'manifest.json').read_text())['classes']
bias=np.array(json.loads((BASE/'full_selection'/RUN/'selected_bias.json').read_text())['bias'],dtype='f4')
ASN=np.unique(np.load(OUT/'asn.npy'),return_inverse=True)[1].astype('f4')
ONLY=sys.argv[1].split(',') if len(sys.argv)>1 else None;TAG=sys.argv[2] if len(sys.argv)>2 else ''
rows=np.load(OUT/'flowstats_rows.npy');FS=np.load(OUT/'flowstats.npy');Xall=np.load(DATA/'X.npy',mmap_mode='r');yall=np.load(DATA/'y.npy',mmap_mode='r')
def part(key):
    ix=np.load(DATA/f'{key}_indices.npy');X=np.array(Xall[ix],dtype='f4');S=np.load(BASE/f'full_{key}'/RUN/'logits.npy').astype('f4')+bias
    fs=FS[np.searchsorted(rows,ix)];assert np.array_equal(rows[np.searchsorted(rows,ix)],ix)
    return dict(y=np.array(yall[ix]).astype('i8'),S=S,size=X[:,2]*X[:,1],length=(X[:,1]!=0).sum(1,keepdims=True).astype('f4'),ipt=np.log1p(X[:,0]),flow=np.log1p(fs),asn=ASN[np.searchsorted(rows,ix)][:,None])
cal,sel=part('calibration'),part('selection')
SETS={'scores':['S'],'first30':['S','size','length'],'+time':['S','size','length','ipt'],'+flow':['S','size','length','flow'],'+time+flow':['S','size','length','ipt','flow'],'+network':['S','size','length','asn']}
if ONLY:SETS={k:v for k,v in SETS.items() if k in ONLY}
model=lambda keys:HGB(max_iter=150,learning_rate=.08,max_leaf_nodes=31,random_state=0,categorical_features=[C+31] if 'asn' in keys else None)
feat=lambda p,keys,m:np.column_stack([p[k][m] for k in keys])
def top2(S,c):
    order=np.argpartition(-S,1,axis=1)[:,:2];return (order==c).any(1)
def f1(y,pred,c):
    tp=((y==c)&(pred==c)).sum();return 200*tp/max((y==c).sum()+(pred==c).sum(),1)
def macro(y,pred):
    cm=np.bincount(y*C+pred,minlength=C*C).reshape(C,C);d=cm.sum(0)+cm.sum(1);return 100*np.divide(2*cm.diagonal(),d,out=np.zeros(C),where=d>0).mean()
base_pred=sel['S'].argmax(1);base_cal=cal['S'].argmax(1);print('teacher macro F1',round(macro(sel['y'],base_pred),2),flush=True)
targets=[classes.index(n) for n in ['usercentrics','google-imasdk','google-translate','facebook-messenger','dm-de','joinhoney','connectad','google-drive','google-docs','google-fonts']]
table=[];combined={k:base_pred.copy() for k in SETS}
for c in targets:
    mc,ms=top2(cal['S'],c),top2(sel['S'],c);yc=(cal['y'][mc]==c).astype('i8')
    other=sel['S'].copy();other[:,c]=-np.inf;other=other.argmax(1)
    row=dict(service=classes[c],support=int((sel['y']==c).sum()),candidates=int(ms.sum()),class_in_candidates_pct=round(100*float(ms[sel['y']==c].mean()),1),teacher=round(f1(sel['y'],base_pred,c),1))
    for name,keys in SETS.items():
        A=feat(cal,keys,mc);oof=np.zeros(len(yc))
        for tr,te in StratifiedKFold(5,shuffle=True,random_state=0).split(A,yc):
            oof[te]=model(keys).fit(A[tr],yc[tr]).predict_proba(A[te])[:,1]
        total=(cal['y']==c).sum();grid=np.linspace(.05,.95,37)
        thr=max(grid,key=lambda t:2*((oof>=t)&(yc==1)).sum()/max(total+(oof>=t).sum(),1))
        p=model(keys).fit(A,yc).predict_proba(feat(sel,keys,ms))[:,1]
        pred=base_pred.copy();idx=np.flatnonzero(ms);pred[idx]=np.where(p>=thr,c,other[idx]);row[name]=round(f1(sel['y'],pred,c),1)
        combined[name][idx]=pred[idx]
    table.append(row);print(row,flush=True)
summary={k:round(macro(sel['y'],v),2) for k,v in combined.items()};print('macro F1 with all ten verifiers',summary)
# fonts/gstatic treated as one service
g,f=classes.index('google-gstatic'),classes.index('google-fonts');ym=np.where(sel['y']==f,g,sel['y']);pm=np.where(base_pred==f,g,base_pred)
cm=np.bincount(ym*C+pm,minlength=C*C).reshape(C,C);d=cm.sum(0)+cm.sum(1);keep=np.arange(C)!=f;per=np.divide(2*cm.diagonal(),d,out=np.zeros(C),where=d>0)
merged=dict(merged_class_f1=round(100*per[g],1),macro_52=round(100*per[keep].mean(),2),gstatic_before=round(f1(sel['y'],base_pred,g),1),fonts_before=round(f1(sel['y'],base_pred,f),1));print('fonts+gstatic merged',merged)
with (OUT/f'prescribe{TAG}.csv').open('w',newline='') as fh:
    w=csv.DictWriter(fh,fieldnames=list(table[0]));w.writeheader();w.writerows(table)
(OUT/f'prescribe{TAG}.json').write_text(json.dumps(dict(table=table,macro_all_verifiers=summary,teacher_macro=round(macro(sel['y'],base_pred),2),fonts_gstatic_merged=merged),ensure_ascii=False,indent=1))
