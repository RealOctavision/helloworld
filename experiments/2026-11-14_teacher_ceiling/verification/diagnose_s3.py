"""Reproduce the reported S3 failure and instrument its training trajectory.
No hyperparameter search or method selection; one fixed existing configuration.
"""
from pathlib import Path
import sys,time,json,numpy as np
from threadpoolctl import threadpool_limits
from sklearn.ensemble import HistGradientBoostingClassifier as HGB
from scipy.special import logsumexp
O=Path(__file__).resolve().parent;sys.path.insert(0,str(O.parent));import probe as P
M,catidx=P.build(['ppi','type','hdr_num','hdr_cat','eng']);idx=np.flatnonzero(P.tr_all);test=np.flatnonzero(P.te);rng=np.random.default_rng(161114);sample=rng.choice(idx,10000,replace=False)
clf=HGB(max_iter=150,learning_rate=.05,max_leaf_nodes=63,min_samples_leaf=20,early_stopping=False,categorical_features=catidx,random_state=0)
start=time.time()
with threadpool_limits(limits=2):
 clf.fit(M[idx],P.y[idx]);curve=[]
 for it,raw in enumerate(clf._staged_raw_predict(M[sample]),1):
  if it%10 and it!=1:continue
  loss=logsumexp(raw,axis=1)-raw[np.arange(len(sample)),P.y[sample]];curve.append({'iteration':it,'train_sample_logloss':float(loss.mean()),'max_abs_logit':float(abs(raw).max()),'train_sample_accuracy':float((raw.argmax(1)==P.y[sample]).mean())})
 pp=clf.predict_proba(M[test]);yp=clf.classes_[pp.argmax(1)];m=P.metrics(P.y[test],yp)
 old=np.load(O.parent/'s3_pred.npz');same=float((yp==old['pp'].argmax(1)).mean());out={'time_sec':time.time()-start,'macro_f1':m['macro_f1'],'train_curve':curve,'old_halfprecision_argmax_agreement':same,'all_input_finite':bool(np.isfinite(M).all()),'all_output_finite':bool(np.isfinite(pp).all()),'maxprob_eq1_fraction':float((pp.max(1)==1).mean()),'wrong_maxprob_eq1_fraction':float(((pp.max(1)==1)&(yp!=P.y[test])).mean())}
(O/'s3_diagnosis.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out),flush=True)
