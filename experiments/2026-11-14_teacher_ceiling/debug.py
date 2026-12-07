import numpy as np, probe as P
from pathlib import Path
from sklearn.ensemble import HistGradientBoostingClassifier as HGB
ev=np.load(Path(P.HERE).parents[0]/'2026-10-30_midterm_restart/prepared/google_included20/evaluation_202504.npz')
ids=P.P['id'][P.te]; o=np.argsort(ev['id']); o2=np.argsort(ids)
print('label match with prepared eval:',(ev['y'][o]==P.y[P.te][o2]).mean(), 'PPI match:',np.array_equal(ev['X'][o][:1000,2,:]*ev['X'][o][:1000,1,:],P.ss[P.te][o2][:1000].astype(int)))
rng=np.random.default_rng(0); idx=rng.choice(np.flatnonzero(P.tr_all),60000,replace=False); M,_=P.build(['ppi'])
for bal,lr,it in [(True,0.1,60),(False,0.1,60),(False,0.05,150)]:
    clf=HGB(max_iter=it,learning_rate=lr,max_leaf_nodes=63,early_stopping=False,class_weight='balanced' if bal else None,random_state=0).fit(M[idx],P.y[idx])
    tr=(clf.predict(M[idx])==P.y[idx]).mean(); te=P.metrics(P.y[P.te],clf.predict(M[P.te]))
    hold=np.setdiff1d(np.flatnonzero(P.tr_all),idx)[:60000]; h=(clf.predict(M[hold])==P.y[hold]).mean()
    print(bal,lr,it,'train acc',round(tr,3),'Q1 holdout acc',round(h,3),'Apr macroF1',round(te['macro_f1'],1),'Apr acc',round(te['accuracy'],1))
