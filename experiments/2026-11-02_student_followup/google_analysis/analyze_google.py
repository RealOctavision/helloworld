"""Google-only observed-PPI audit. Descriptive, no fits or evaluation selection.

Reuse frozen monthly populations and predictions. Primary prefix comparisons
cap each service at 500 rows; full-population error/census counts retain support.
"""
from pathlib import Path
import csv, hashlib, json, sys, time
import numpy as np
from scipy.stats import rankdata

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
OLD=ROOT/'experiments/2026-11-01_flow_diagnosis'
IMP=ROOT/'experiments/2026-11-01_student_improvements'
MONTHS=['202501','202504','202505']
SEED=20261102
sys.path.insert(0,str(OLD))
from ppi_patterns import calc, FEATURES, token

def dump(name,obj):
    (HERE/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def save(name,rows):
    if not rows:return
    with (HERE/name).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def auc(a,b):
    ranks=rankdata(np.r_[a,b]);return float((ranks[:len(a)].sum()-len(a)*(len(a)+1)/2)/(len(a)*len(b)))
def key(a):
    a=np.ascontiguousarray(a)
    return a.reshape(len(a),-1).view(f'V{a.dtype.itemsize*a.reshape(len(a),-1).shape[1]}').ravel()
def mode(a):
    v,c=np.unique(a,return_counts=True);j=int(c.argmax());return dict(value=int(v[j]),n=int(c[j]),fraction=float(c[j]/len(a)))
def ratio(a):return float(np.mean(a))

def main():
    t=time.perf_counter()
    man=json.loads((OLD/'manifest.json').read_text());names=man['cohorts']['google_only20']['classes'];C=len(names)
    features=np.load(OLD/'features.npy',mmap_mode='r')
    prefix=[];service_prefix=[];pairs=[];cases=[];service=[];errors=[];strata=[];sources={};all_data={};sample_ids={}
    for mo in MONTHS:
        p=IMP/'evaluation_inputs'/f'google_only20_{mo}.npz';q=OLD/'evaluation_joins'/f'google_only20_{mo}.npz'
        sources[str(p.relative_to(ROOT))]=sha(p);sources[str(q.relative_to(ROOT))]=sha(q)
        z=dict(np.load(p));j=dict(np.load(q));assert np.array_equal(z['id'],j['id']) and np.array_equal(z['y'],j['y'])
        x=z['X'];y=z['y'];ids=z['id'];pred=j['predictions'];correct=pred==y[None,None,:]
        new={}
        for variant in ['size_embedding_KD','long150','full_stats']:
            new[variant]=np.stack([np.load(IMP/'evaluation'/'google_only20'/mo/f'{variant}_s{s}'/'predictions.npz')['predicted_label'] for s in range(201,206)])
        stats,_=calc(x.transpose(0,2,1));fs=features[j['feature_row']];fx={n:i for i,n in enumerate(FEATURES)}
        selected=[]
        for lab,s in enumerate(names):
            ix=np.flatnonzero(y==lab);n=len(ix);rng=np.random.default_rng(SEED+lab*100+int(mo[-2:]));si=rng.permutation(ix)[:500];selected.extend(si.tolist())
            size_mode=mode(x[ix,2,0]);sd=x[ix,1]*x[ix,2]
            r=dict(service=s,month=mo,n=n,prefix_sample_n=len(si),length_median=float(np.median(stats[ix,fx['length']])),short_le10_fraction=ratio(stats[ix,fx['length']]<=10),
              first_size_mode=size_mode['value'],first_size_mode_fraction=size_mode['fraction'],span_ms_median=float(np.median(stats[ix,fx['span_ms']])),
              reverse_fraction_median=float(np.median(stats[ix,fx['reverse_fraction']])),switches_median=float(np.median(stats[ix,fx['switches']])),
              zero_gap_fraction_median=float(np.median(stats[ix,fx['zero_gap_fraction']])),max_gap_ms_median=float(np.median(stats[ix,fx['max_gap_ms']])),
              forward_large_count_median=float(np.median(stats[ix,fx['forward_large_count']])),reverse_large_count_median=float(np.median(stats[ix,fx['reverse_large_count']])),
              after10_forward_large_median=float(np.median(stats[ix,fx['after10_forward_large']])),after10_reverse_large_median=float(np.median(stats[ix,fx['after10_reverse_large']])),
              full_packets_median=float(np.median(fs[ix,21])),full_duration_s_median=float(np.median(fs[ix,23])),more_than_observed_fraction=ratio(fs[ix,28]>0),
              M2_recall=ratio(correct[2][:,ix]),M3_recall=ratio(correct[3][:,ix]),M5_recall=ratio(correct[5][:,ix]),
              embedding_KD_recall=ratio(new['size_embedding_KD'][:,ix]==lab),long150_recall=ratio(new['long150'][:,ix]==lab),full_stats_recall=ratio(new['full_stats'][:,ix]==lab),
              teacher_only_fraction=ratio(correct[2][:,ix]&~correct[3][:,ix]),both_wrong_fraction=ratio(~correct[2][:,ix]&~correct[3][:,ix]))
            service.append(r)
            for model,pp in [('M2',pred[2]),('M3',pred[3]),('embedding_KD',new['size_embedding_KD']),('full_stats',new['full_stats'])]:
                counts=np.bincount(pp[:,ix].ravel(),minlength=C)/(5*n);top=[k for k in np.argsort(-counts) if k!=lab][:3]
                for rank,k in enumerate(top,1):errors.append(dict(service=s,month=mo,model=model,target=names[k],fraction=float(counts[k]),n=n,rank=rank))
            length=stats[:,fx['length']]
            for lo,hi in [(1,10),(11,20),(21,29),(30,30)]:
                a=ix[(length[ix]>=lo)&(length[ix]<=hi)]
                if len(a):strata.append(dict(service=s,month=mo,length_group=f'{lo}-{hi}',n=len(a),M2_recall=ratio(correct[2][:,a]),M3_recall=ratio(correct[3][:,a]),embedding_KD_recall=ratio(new['size_embedding_KD'][:,a]==lab)))
            # One deterministic randomly selected real example per category, using seed201.
            for ci,(cat,mask) in enumerate([('teacher_correct_student_wrong',correct[2,0]&~correct[3,0]),('both_wrong',~correct[2,0]&~correct[3,0]),('both_correct',correct[2,0]&correct[3,0])]):
                cand=ix[mask[ix]]
                if not len(cand):continue
                k=int(np.random.default_rng(SEED+lab*100+int(mo[-2:])*10+ci).choice(cand));ln=int(length[k])
                cases.append(dict(service=s,month=mo,category=cat,category_support_seed201=len(cand),source_id=int(ids[k]),seed=201,
                    M2=names[int(pred[2,0,k])],M3=names[int(pred[3,0,k])],embedding_KD=names[int(new['size_embedding_KD'][0,k])],full_stats=names[int(new['full_stats'][0,k])],
                    signed_sizes=(x[k,1,:ln]*x[k,2,:ln]).tolist(),ipt_ms=x[k,0,:ln].tolist(),packets_ipt_dir_size=x[k,:,:ln].T.tolist(),
                    full_packets=float(fs[k,21]),full_duration_s=float(fs[k,23]),full_reverse_packet_fraction=float(fs[k,24])))
        si=np.array(selected);xx=x[si];yy=y[si];sample_ids[mo]=ids[si].tolist();support=np.bincount(yy,minlength=C)
        representations={'exact_PPI':xx,'exact_DIR_SIZE':xx[:,1:,:],'coarse_DIR_SIZE':token(xx.transpose(0,2,1))[:,None,:]}
        for rep,a in representations.items():
            for k in [4,8,16,30]:
                sig=key(a[:,:,:k]);_,inv,ct=np.unique(sig,return_inverse=True,return_counts=True);hist=np.zeros((len(ct),C),dtype='i4');np.add.at(hist,(inv,yy),1)
                multiple=(hist>0).sum(1)>1;weights=hist/support[None,:];empirical_bound=float(weights.max(1).sum()/C)
                rates=[ratio(multiple[inv[yy==lab]]) for lab in range(C)]
                prefix.append(dict(month=mo,representation=rep,packets=k,n=len(si),signature_groups=len(ct),unique_signature_row_fraction=float(ct[ct==1].sum()/len(si)),
                    cross_service_collision_macro=float(np.mean(rates)),cross_service_collision_micro=ratio(multiple[inv]),
                    empirical_signature_balanced_accuracy_upper=empirical_bound,interpretation='Descriptive in-sample signature lookup; unique signatures are trivially pure, not held-out accuracy or Bayes limit.'))
                for lab,s in enumerate(names):
                    ov=np.minimum(weights[:,lab,None],weights).sum(0);ov[lab]=-1;competitors=np.argsort(-ov)[:3]
                    service_prefix.append(dict(service=s,month=mo,representation=rep,packets=k,n=int(support[lab]),collision_fraction=rates[lab],
                      overlap_peer=names[int(competitors[0])],overlap_mass=float(ov[competitors[0]])))
                for l in range(C):
                    for r in range(l+1,C):pairs.append(dict(service_a=names[l],service_b=names[r],month=mo,representation=rep,packets=k,n_a=int(support[l]),n_b=int(support[r]),overlap_mass=float(np.minimum(weights[:,l],weights[:,r]).sum())))
        # Full canonical PPI equality is separate from coarse shape sharing.
        for k in [4,30]:
            sig=key(x[:,:,:k]);_,inv,ct=np.unique(sig,return_inverse=True,return_counts=True)
            lo=np.full(len(ct),C);hi=np.full(len(ct),-1);np.minimum.at(lo,inv,y);np.maximum.at(hi,inv,y);bad=lo!=hi
            for lab,s in enumerate(names):service_prefix.append(dict(service=s,month=mo,representation='full_population_exact_PPI',packets=k,n=int((y==lab).sum()),collision_fraction=ratio(bad[inv[y==lab]]),overlap_peer='',overlap_mass=''))
        all_data[mo]=dict(X=x,y=y,id=ids,feature_row=j['feature_row'])
        print(mo,len(y),round(time.perf_counter()-t,1),flush=True)
    # Within a shared first-four signed-size template, test which later packet differs.
    # Pairs come from previously observed top April M3 confusions; all descriptive.
    chosen=set()
    for r in errors:
        if r['month']=='202504' and r['model']=='M3' and r['rank']==1:chosen.add(tuple(sorted([r['service'],r['target']])))
    conditional=[];conditional_cases=[]
    j=all_data['202501'];xx=j['X'];yy=j['y'];signed=xx[:,1]*xx[:,2];sg=key(signed[:,:4]);uni,inv=np.unique(sg,return_inverse=True)
    for sa,sb in sorted(chosen):
        la,lb=names.index(sa),names.index(sb);ia=np.flatnonzero(yy==la);ib=np.flatnonzero(yy==lb)
        ca=np.bincount(inv[ia],minlength=len(uni));cb=np.bincount(inv[ib],minlength=len(uni));common=np.minimum(ca,cb);g=int(common.argmax())
        if common[g]<20:continue
        a=ia[inv[ia]==g];b=ib[inv[ib]==g];pattern=signed[a[0],:4];best=None
        for pos in range(4,30):
            aa=a[xx[a,1,pos]!=0];bb=b[xx[b,1,pos]!=0]
            if min(len(aa),len(bb))<20:continue
            u=auc(signed[aa,pos],signed[bb,pos]);score=abs(u-.5)
            if best is None or score>best[0]:best=(score,pos,1 if u>=.5 else -1)
        if best is None:continue
        _,pos,direction=best
        for mo,data in all_data.items():
            x=data['X'];y=data['y'];ss=x[:,1]*x[:,2];match=np.all(ss[:,:4]==pattern,axis=1);valid=x[:,1,pos]!=0
            aa=np.flatnonzero(match&valid&(y==la));bb=np.flatnonzero(match&valid&(y==lb));na,nb=len(aa),len(bb)
            if min(na,nb)==0:continue
            u=auc(ss[aa,pos],ss[bb,pos]);oriented=u if direction==1 else 1-u
            conditional.append(dict(service_a=sa,service_b=sb,month=mo,first4_signed_sizes=json.dumps(pattern.tolist()),packet=pos+1,n_a=na,n_b=nb,
               oriented_auc=float(oriented),jan_selected_direction=direction,median_a=float(np.median(ss[aa,pos])),median_b=float(np.median(ss[bb,pos])),
               iqr_a=json.dumps(np.quantile(ss[aa,pos],[.25,.75]).tolist()),iqr_b=json.dumps(np.quantile(ss[bb,pos],[.25,.75]).tolist())))
            if mo in ['202501','202504']:
                for lab,arr,name in [(la,aa,sa),(lb,bb,sb)]:
                    med=np.median(ss[arr,pos]);k=int(arr[np.argmin(np.abs(ss[arr,pos]-med))]);ln=int((x[k,1]!=0).sum())
                    conditional_cases.append(dict(service=name,paired_with=sb if name==sa else sa,month=mo,source_id=int(data['id'][k]),first4_signed_sizes=pattern.tolist(),selected_packet=pos+1,
                        signed_sizes=ss[k,:ln].tolist(),ipt_ms=x[k,0,:ln].tolist(),selection='closest observed selected-packet value to its service conditional median; first source row breaks ties'))
    save('prefix_summary.csv',prefix);save('service_prefix.csv',service_prefix);save('pair_overlap.csv',pairs)
    save('service_summary.csv',service);save('top_confusions.csv',errors);save('length_strata.csv',strata);save('conditional_late_packet.csv',conditional)
    dump('actual_examples.json',cases);dump('conditional_examples.json',conditional_cases);dump('prefix_sample_ids.json',sample_ids)
    dump('manifest.json',dict(completed=True,created_utc=__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat(),services=names,months=MONTHS,
       evaluation_flows=sum(r['n'] for r in service),prefix_sample_cap=500,prefix_sample_seed=SEED,prefix_sample_total=sum(len(v) for v in sample_ids.values()),
       actual_examples=len(cases),conditional_examples=len(conditional_cases),sources=sources,new_training_fits=0,elapsed_seconds=time.perf_counter()-t,
       limits=['Only first maximum30 ordered PPI is stored; later packet-by-packet content cannot be reconstructed.',
       'Evaluation rows already exclude training/development overlaps. No new train/test split or independent test.',
       'Prefix collision depends on finite sample size; cap500 still leaves sparse services with fewer rows. Monthly change in collision alone is not proof of drift.',
       'Exact equality, coarse shape sharing, and model confusion are distinct. No handshake/payload state was observed.',
       'January-selected conditional packet AUC is exploratory; multiple candidate positions inspected and service pairs chosen post hoc.',
       'Five-seed paired correctness rates describe shared evaluation rows, not five independent datasets.']))
    print('COMPLETE',round(time.perf_counter()-t,1),flush=True)

if __name__=='__main__':main()
