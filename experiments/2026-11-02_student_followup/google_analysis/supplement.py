"""Finite observed alias groups, predictive concentration, motif alignment."""
from analyze_google import *
from ppi_motif_checks import motifs

def main():
    man=json.loads((OLD/'manifest.json').read_text());names=man['cohorts']['google_only20']['classes'];C=len(names)
    aliases=[];aggregate=[];concentration=[];alignment=[];audit=[]
    examples=json.loads((HERE/'actual_examples.json').read_text())
    raw=np.load(ROOT/'experiments/2026-10-28_data_audit/ppi.npy',mmap_mode='r')
    cache=np.load(OLD/'cache_rows.npy',mmap_mode='r')
    for mo in MONTHS:
        z=dict(np.load(IMP/'evaluation_inputs'/f'google_only20_{mo}.npz'));j=dict(np.load(OLD/'evaluation_joins'/f'google_only20_{mo}.npz'))
        x,y,ids=z['X'],z['y'],z['id'];n=len(y);support=np.bincount(y,minlength=C)
        sig=key(x);_,first,inv,ct=np.unique(sig,return_index=True,return_inverse=True,return_counts=True)
        lo=np.full(len(ct),C);hi=np.full(len(ct),-1);np.minimum.at(lo,inv,y);np.maximum.at(hi,inv,y);bad=lo!=hi
        ambiguous=np.flatnonzero(bad);observed_error=0;balanced_error=0.;short=0
        for g in ambiguous:
            ix=np.flatnonzero(inv==g);hist=np.bincount(y[ix],minlength=C);weighted=hist/support
            observed_error+=len(ix)-hist.max();balanced_error+=(weighted.sum()-weighted.max())/C
            ln=int((x[first[g],1]!=0).sum());short+=int(len(ix)) if ln<=10 else 0
            aliases.append(dict(month=mo,group_rows=len(ix),valid_packets=ln,labels=json.dumps({names[k]:int(hist[k]) for k in np.flatnonzero(hist)},ensure_ascii=False),
                 source_ids=json.dumps(ids[ix].tolist()),signed_sizes=json.dumps((x[first[g],1,:ln]*x[first[g],2,:ln]).tolist()),ipt_ms=json.dumps(x[first[g],0,:ln].tolist())))
        aggregate.append(dict(month=mo,evaluation_rows=n,cross_label_identical30_groups=len(ambiguous),cross_label_identical30_rows=int(ct[bad].sum()),
             ambiguous_rows_le10_packets=short,empirical_unavoidable_micro_error_fraction=observed_error/n,empirical_unavoidable_equal_class_error_fraction=balanced_error,
             explanation='Within this finite labeled population, identical canonical inputs force at least this error for a deterministic input-only classifier. Not a population Bayes-error estimate.'))
        models={'M2':j['predictions'][2],'M3':j['predictions'][3]}
        for v in ['size_embedding_KD','long150','full_stats']:
            models[v]=np.stack([np.load(IMP/'evaluation'/'google_only20'/mo/f'{v}_s{s}'/'predictions.npz')['predicted_label']for s in range(201,206)])
        for model,pp in models.items():
            hist=np.zeros((C,C))
            for p in pp:hist+=np.bincount(y*C+p,minlength=C*C).reshape(C,C)/5
            norm=hist/support[:,None]
            for lab,name in enumerate(names):concentration.append(dict(month=mo,model=model,predicted_service=name,
                 natural_predicted_fraction=float(hist[:,lab].sum()/n),equal_class_prior_predicted_fraction=float(norm[:,lab].mean()),true_equal_class_fraction=1/C))
        masks,sz,pos=motifs(x.transpose(0,2,1))
        for lab,name in enumerate(names):
            ix=np.flatnonzero((y==lab)&masks['google_common4'])
            if len(ix):
                values,counts=np.unique(pos[ix],return_counts=True);tops=np.argsort(-counts)[:3]
                alignment.append(dict(month=mo,service=name,n_service=int(support[lab]),motif_n=len(ix),motif_fraction=len(ix)/support[lab],
                   following_position_median=float(np.median(pos[ix])),following_position_iqr=json.dumps(np.quantile(pos[ix],[.25,.75]).tolist()),
                   following_size_median=float(np.median(sz[ix])),following_size_iqr=json.dumps(np.quantile(sz[ix],[.25,.75]).tolist()),
                   top_positions=json.dumps([[int(values[k]),int(counts[k])]for k in tops]),
                   M2_recall=ratio(models['M2'][:,ix]==lab),M3_recall=ratio(models['M3'][:,ix]==lab),embedding_KD_recall=ratio(models['size_embedding_KD'][:,ix]==lab)))
        for e in examples:
            if e['month']!=mo:continue
            ix=np.flatnonzero(ids==e['source_id']);assert len(ix)==1;k=ix[0];assert names[y[k]]==e['service']
            ln=int((x[k,1]!=0).sum());assert np.array_equal(x[k,:,:ln].T,e['packets_ipt_dir_size'])
            assert e['M2']==names[models['M2'][0,k]] and e['M3']==names[models['M3'][0,k]]
            r=np.array(raw[cache[j['feature_row'][k]]],dtype='i4');can=r.copy();valid=can[:,1]!=0
            can[:,0]=np.clip(can[:,0],0,65000);can[:,2]=np.clip(can[:,2],1,1500);can*=valid[:,None]
            assert np.array_equal(can,x[k].T)
            e['raw_packets_ipt_dir_size']=r[:ln].tolist();e['raw_signed_sizes']=(r[:ln,1]*r[:ln,2]).tolist();e['raw_ipt_ms']=r[:ln,0].tolist()
            e['canonical_changed_scalar_count']=int((r[:ln]!=can[:ln]).sum())
            audit.append(dict(source_id=e['source_id'],month=mo,service=e['service'],input_and_prediction_exact=True,canonical_matches_raw_transform=True,
                              changed_scalar_count=e['canonical_changed_scalar_count']))
    save('exact_input_alias_groups.csv',sorted(aliases,key=lambda r:(r['month'],-r['group_rows'])))
    save('exact_input_alias_summary.csv',aggregate);save('prediction_concentration.csv',concentration);save('aligned_motif.csv',alignment)
    dump('actual_examples.json',examples)
    dump('example_verification.json',dict(completed=True,checked_cases=len(audit),all_exact=True,records=audit))
    print(json.dumps(aggregate,indent=2))

if __name__=='__main__':main()
