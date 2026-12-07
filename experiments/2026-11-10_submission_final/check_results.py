"""Focused independent checks for the corrected feature definitions and probe outputs."""
from pathlib import Path
import ast,json,numpy as np
P=Path(__file__).resolve().parent;V=P.parent/'2026-11-10_quic_types_verified';O=P.parent/'2026-11-10_stage_feature_analysis'
z=np.load(V/'sample.npz');f=np.load(P/'features_predictions.npz');r=json.loads((P/'results.json').read_text());X=z['ppi'];Q=z['q'];F=f['features'];d=X[:,:,1];s=X[:,:,2];valid=d!=0;lh=(Q&31)!=0
# Compare with the current corrected source, then independently validate strict R6 recurrence.
tree=ast.parse((O/'stage_types.py').read_text());fun=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='feats');env={'np':np,'TF':list(range(19))};exec(compile(ast.Module(body=[fun],type_ignores=[]),str(O/'stage_types.py'),'exec'),env)
legacy=env['feats'](X,Q)[:,[0,3,4,1,2,5,6,7,8,9,10,11,12,13,14,15,16,17,18]]
unchanged=[j for j in range(19) if j!=10];assert np.array_equal(F[:,unchanged],legacy[:,unchanged])
cur=np.zeros(len(X));mx=np.zeros(len(X))
for j in range(30):cur=np.where((d[:,j]<0)&~lh[:,j],cur+s[:,j],0);mx=np.maximum(mx,cur)
assert np.array_equal(F[:,10],mx)
changes=int((F[:,10]!=legacy[:,10]).sum());assert changes==0
# The source snapshot already includes the strict C6 correction; no historical change count is inferred.
# Calculate class probabilities directly for sampled predictions and independently recompute BA.
tr=z['split']=='202501';te=~tr;y=z['y'];services=z['services'];cl=[i for i,a in enumerate(services) if str(a).startswith('google') or a=='youtube'];it=np.flatnonzero(tr&np.isin(y,cl));ie=np.flatnonzero(te&np.isin(y,cl));yt=np.searchsorted(cl,y[it]);ye=np.searchsorted(cl,y[ie]);E=[np.unique(np.quantile(F[tr,j],np.arange(1,24)/24)) for j in range(19)];D=np.column_stack([np.searchsorted(e,F[:,j],side='right') for j,e in enumerate(E)])
sets={'U':range(3),'L':[3,4],'U_L':range(5),'R':range(5,12),'T':range(12,19),'U_L_R':range(12),'all':range(19)};check=np.linspace(0,len(ie)-1,100,dtype=int)
for st,cols in sets.items():
 score=np.zeros((len(check),len(cl)))
 for c in range(len(cl)):
  ii=it[yt==c]
  for j in cols:
   count=np.bincount(D[ii,j],minlength=len(E[j])+1)+1
   score[:,c]+=np.log(count[D[ie[check],j]]/count.sum())
 saved=f['google15__'+st];assert np.array_equal(score.argmax(1),saved[check]);ba=float(np.mean([np.mean(saved[ye==c]==c) for c in range(len(cl))]));assert abs(ba-r['groups']['google15']['features'][st]['ba'])<1e-12
for mo,rr in r['sample_checks'].items():
 assert sum(c['n'] for c in rr['categories'].values())==rr['n']
 assert rr['after_bS']['denominator']+rr['ordinary_missing_bS']==rr['after_bH']['denominator']
 for k in ['after_bH','after_bS']:assert 0<=rr[k]['numerator']<=rr[k]['denominator']
old=json.loads((V/'results.json').read_text())['dedup_sensitivity'];assert r['dedup']['train']==old['train_after'];assert r['dedup']['test']==old['test_after']
out={'unchanged_feature_values_checked':int(F[:,unchanged].size),'R6_mismatches_against_corrected_source':changes,'R6_all_flows_recomputed':len(F),'direct_prediction_cases':700,'BA_values_recomputed':7,'boundary_denominators':'pass','dedup_sample_counts':'match frozen raw-PPI method'}
(P/'checks.json').write_text(json.dumps(out,indent=2));print(out)
