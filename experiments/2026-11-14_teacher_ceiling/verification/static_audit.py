from pathlib import Path
import numpy as np,json
ROOT=Path(__file__).resolve().parents[3];O=Path(__file__).resolve().parent;B=O.parent
p=np.load(B/'pool.npz');x=p['X'];y=p['y'];mo=p['month'];ids=p['id'];cols=p['cols'].tolist();cs=p['classes'].tolist();q=x[:,60:90].astype(np.int16);ss=x[:,30:60];valid=ss!=0;lh=(q&31)!=0;zero=(q&2)!=0;R=zero.any(1);sz=abs(ss);slh=(sz*(ss<0)*lh).sum(1)
out={'n':len(y),'classes':cs,'months':{str(m):{'n':int((mo==m).sum()),'support':np.bincount(y[mo==m],minlength=20).tolist()} for m in np.unique(mo)}}
e=np.load(ROOT/'experiments/2026-10-30_midterm_restart/prepared/google_included20/evaluation_202504.npz');te=mo==202504;ix=np.argsort(ids[te]);ex=np.argsort(e['id']);assert np.array_equal(ids[te][ix],e['id'][ex]);assert np.array_equal(y[te][ix],e['y'][ex]);assert len(np.unique(ids))==len(ids)
out['test_id_label_match']=True;out['raw_vs_canonical']= {'signed_size_different_flows':int((ss[te][ix]!=(e['X'][ex,1]*e['X'][ex,2])).any(1).sum()),'ipt_different_flows':int((x[te,:30][ix]!=e['X'][ex,0]).any(1).sum()),'max_ipt':float(x[te,:30].max()),'max_size':float(sz[te].max())}
for m in np.unique(mo):
 sel=mo==m;v=valid[sel];l=lh[sel]&v;z=zero[sel]&v;keep=v&~l
 out['months'][str(m)].update(long_datagrams=int(l.sum()),zero_rtt_datagrams_removed=int(z.sum()),zero_rtt_flows=int(z.any(1).sum()),removed_0rtt_without_initial_or_handshake=int((z&((q[sel]&5)==0)).sum()),all_packets_removed_flows=int((~keep.any(1)).sum()),kept_median=float(np.median(keep.sum(1))),removed_median=float(np.median(l.sum(1))),short_flows_at_most30_total=int(((x[sel,cols.index('PACKETS')]+x[sel,cols.index('PACKETS_REV')])<=30).sum()))
out['shift']={}
for service in ['google-calendar','google-usercontent','google-ads','discord','instagram']:
 c=cs.index(service);v={}
 for m in np.unique(mo):
  a=(y==c)&(mo==m);v[str(m)]={'n':int(a.sum()),'median_server_long_bytes':float(np.median(slh[a])),'first_1250_share':float((sz[a,0]==1250).mean()),'r_share':float(R[a].mean()),'first_direction_client_share':float((ss[a,0]>0).mean()),'median_server_long_bytes_R':float(np.median(slh[a&R])) if (a&R).any() else None,'median_server_long_bytes_N':float(np.median(slh[a&~R])) if (a&~R).any() else None}
 out['shift'][service]=v
# Full flow header scalars already enter S2, before the so-called flow stats rung.
zr=x[:,cols.index('QUIC_ZERO_RTT')]>0;out['wholeflow_0rtt_vs_first30']={str(m):int(((zr!=R)&(mo==m)).sum()) for m in np.unique(mo)}
# Class and period counts show the daily cap in the sampling design.
res=json.loads((B/'results.json').read_text());detail=json.loads((B/'detail.json').read_text());pred=np.load(B/'s2_pred.npz');yp=pred['pp'].argmax(1);assert np.array_equal(pred['y'],y[te]);cm=np.bincount(y[te]*20+yp,minlength=400).reshape(20,20);saved=np.array(detail['q1_s2']['confusion']);out['s2_halfprecision_prediction_confusion_absolute_difference']=int(abs(cm-saved).sum())
out['rare_services']={};contrib=0
for name in ['google-drive','google-docs','google-translate','google-imasdk']:
 c=cs.index(name);v={k:detail['q1_s2'][k][c] for k in ['precision','recall','f1']};v.update(train_q1=int(((y==c)&(mo<202504)).sum()),test=int((y[te]==c).sum()),true_positive=int(saved[c,c]),false_positive=int(saved[:,c].sum()-saved[c,c]),false_negative=int(saved[c].sum()-saved[c,c]));contrib+=(1-v['f1'])*100/20;out['rare_services'][name]=v
out['rare_four_deficit_pp_S2']=contrib;out['rare_four_fraction_S2_deficit']=contrib/(100-detail['q1_s2']['macro_f1'])
# Paired seed result, with t interval descriptive for the 5 sampling seeds.
for feat in ['PPI','PPI+유형']:
 a=np.array(res['small'][feat+' | random']['per_seed_f1']);b=np.array(res['small'][feat+' | type_balanced']['per_seed_f1']);d=b-a;out['balanced_'+feat]={'per_seed_difference_pp':d.tolist(),'mean_pp':float(d.mean()),'paired_t95_pp':(d.mean()+np.array([-1,1])*2.776445105*d.std(ddof=1)/np.sqrt(5)).tolist(),'positive_seeds':int((d>0).sum())}
# Existing half-precision S3 outputs are evidence of failure, not its cause.
s3=np.load(B/'s3_pred.npz');pp=s3['pp'];out['S3_probabilities']={'all_finite':bool(np.isfinite(pp).all()),'maxprob_eq1_fraction':float((pp.max(1)==1).mean()),'wrong_maxprob_eq1_fraction':float(((pp.max(1)==1)&(pp.argmax(1)!=s3['y'])).mean()),'zero_true_probability_fraction':float((pp[np.arange(len(pp)),s3['y']]==0).mean())}
(O/'static.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n');print(json.dumps(out,ensure_ascii=False))
