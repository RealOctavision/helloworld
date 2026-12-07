"""Same-ID 5/10/30-packet cohorts, retaining cross-label prefix ambiguity."""
import argparse
import json
from pathlib import Path

import numpy as np
from prepare import HERE,CLASSES,hashes,digest,write_json,subset,counts,save,scan

OUT=HERE/'prefix_data'


def unique_label_prefix(a):
    x=a['X'].copy();x[:,:,5:]=0;h=hashes(x)
    # Keep one source representative per input/label pair; conflicting labels
    # for an identical short input remain in the task and are reported.
    first={};labels={}
    for i,(key,label) in enumerate(zip(h,a['y'])):
        first.setdefault((key,int(label)),i);labels.setdefault(key,set()).add(int(label))
    keep=np.asarray(sorted(first.values()),dtype=np.int64)
    ambiguous={key for key,values in labels.items() if len(values)>1}
    return subset(a,keep),h[keep],dict(original_rows=len(h),retained_rows=len(keep),
        ambiguous_hashes=len(ambiguous),original_rows_with_ambiguous_prefix=int(np.isin(h,list(ambiguous)).sum()))


def view(a,n):
    b={k:v.copy() for k,v in a.items()};b['X'][:,:,n:]=0;b['hash']=hashes(b['X']);return b


def describe_ambiguity(a):
    groups={}
    for key,label in zip(a['hash'],a['y']):groups.setdefault(key,[]).append(int(label))
    top=sum(int(np.bincount(values,minlength=6).max()) for values in groups.values())
    return dict(unique_inputs=len(groups),rows=len(a['y']),identical_input_accuracy_ceiling=top/len(a['y']),
                conflicting_input_groups=sum(len(set(v))>1 for v in groups.values()))


def development():
    OUT.mkdir(exist_ok=True)
    path=OUT/'manifest.json'
    if path.exists():
        m=json.loads(path.read_text())
        if m['script_sha256']!=digest(__file__):raise ValueError('Prefix preparation changed')
        for f,x in m['artifacts'].items():
            if digest(OUT/f)!=x['sha256']:raise ValueError('Prefix artifact changed '+f)
        print('Prefix development data reused',flush=True);return
    base=json.loads((HERE/'data/manifest.json').read_text());original=[]
    for role in ['train','validation']:
        f=HERE/'data'/f'pool_{role}.npz'
        if digest(f)!=base['artifacts'][f.name]['sha256']:raise ValueError('Original pool changed')
        with np.load(f,allow_pickle=False) as z:original.append({k:z[k].copy() for k in z.files})
    tr,htr,rt=unique_label_prefix(original[0]);v,hv,rv=unique_label_prefix(original[1])
    jan5=view(original[0],5)['hash'];overlap=np.isin(hv,jan5);v=subset(v,~overlap)
    if min(counts(tr))<800 or min(counts(v))<200:raise ValueError('Insufficient common-prefix support')
    if np.intersect1d(view(tr,5)['hash'],view(v,5)['hash']).size:raise ValueError('Prefix split leakage')
    artifacts={}
    for role,a in [('pool_train',tr),('pool_validation',v)]:artifacts[role+'.npz']=save(OUT/(role+'.npz'),a)
    janfeb5=np.unique(np.concatenate([jan5,view(original[1],5)['hash']]))
    np.save(OUT/'all_development_prefix5_hashes.npy',janfeb5,allow_pickle=False)
    for seed in [42,43,44]:
        rng=np.random.default_rng(seed);orders=[]
        for a in [tr,v]:orders.append([rng.permutation(np.flatnonzero(a['y']==i)) for i in range(6)])
        for budget,nt,nv in [(50,40,10),(200,160,40),(1000,800,200)]:
            for role,a,order,num in [('train',tr,orders[0],nt),('validation',v,orders[1],nv)]:
                idx=np.concatenate([x[:num] for x in order]);selected=subset(a,idx);ids=None
                for n in [5,10,30]:
                    b=view(selected,n);assert counts(b)==[num]*6
                    if ids is None:ids=b['id'].copy()
                    else:assert np.array_equal(ids,b['id'])
                    name=f'packet{n}_seed{seed}_n{budget}_{role}.npz';artifacts[name]=save(OUT/name,b)
                    artifacts[name]['ambiguity']=describe_ambiguity(b)
    m=dict(status='prepared',script_sha256=digest(__file__),base_manifest_sha256=digest(HERE/'data/manifest.json'),
           classes=CLASSES,packet_counts=[5,10,30],train_counts=counts(tr),validation_counts=counts(v),
           cohort='Same IDs across all packet counts, selected from unique 5-packet input/label pairs; conflicting short-input labels retained',
           exclusion='February 5-packet inputs found anywhere in January are excluded; no March read during preparation',
           original_reports=dict(train=rt,validation=rv,validation_input_pairs_matching_january_removed=int(overlap.sum())),
           all_development_prefix5_hashes_sha256=digest(OUT/'all_development_prefix5_hashes.npy'),artifacts=artifacts,
           limitations=['Conditional novel-prefix cohort, not every real-world flow',
                        '5/10/30 describes at most that many observed packets; no online waiting-latency guarantee',
                        'Teacher settings may be inherited from original full30 development; not a strict total-label-cost claim'])
    write_json(path,m);print(json.dumps(dict(status='prepared',train=counts(tr),validation=counts(v),artifacts=len(artifacts))),flush=True)


def temporal_test():
    frozen=HERE/'frozen_selection.json'
    if not frozen.exists():raise ValueError('Freeze selection before prefix temporal test')
    if (OUT/'test_manifest.json').exists():return
    m=json.loads((OUT/'manifest.json').read_text())
    if digest(OUT/'all_development_prefix5_hashes.npy')!=m['all_development_prefix5_hashes_sha256']:raise ValueError('Development exclusion set changed')
    raw,quality=scan('202503');test,h,report=unique_label_prefix(raw)
    seen=np.load(OUT/'all_development_prefix5_hashes.npy',allow_pickle=False)
    shared=np.isin(h,seen);test=subset(test,~shared);available=counts(test);n=min(200,min(available))
    if n<10:raise ValueError('Insufficient March prefix support '+str(available))
    rng=np.random.default_rng(20261005);idx=np.concatenate([rng.permutation(np.flatnonzero(test['y']==i))[:n] for i in range(6)])
    selected=subset(test,idx);artifacts={}
    for packet_count in [5,10,30]:
        a=view(selected,packet_count);name=f'packet{packet_count}_test_march.npz'
        artifacts[name]=save(OUT/name,a);artifacts[name]['ambiguity']=describe_ambiguity(a)
    write_json(OUT/'test_manifest.json',dict(available=available,per_class=n,cohort_report=report,quality=quality,
               input_pairs_matching_development_removed=int(shared.sum()),frozen_sha256=digest(frozen),artifacts=artifacts,
               scope='Same-ID temporal holdout from this campaign, with cross-label short-input ambiguity retained'))
    print(json.dumps(dict(status='prefix_test_prepared',available=available,per_class=n)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--test',action='store_true');a=p.parse_args()
    temporal_test() if a.test else development()
