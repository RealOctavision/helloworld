"""Historical, closed 20-way evaluation of four frozen students at two external sites."""
from pathlib import Path
from datetime import datetime, timezone
import copy
import csv
import sys

import numpy as np
import torch

OUT=Path(__file__).resolve().parent
LEG=OUT.parent
sys.path.insert(0,str(LEG))
import compare as old
D=old.D
V=D/'vintage_target_adaptation';MID=V/'middle_followup';PRES=V/'preserve_source_only'
sys.path.insert(0,str(MID))
from train_middle import st,w44
from vintage_utils import keys,sha,load,dump,table,names


def rows(file):
    with file.open() as f:return list(csv.DictReader(f))


def students(seed):
    base=st.load(seed,'expanded_KD')
    base_digest=st.weights_hash(base)
    lp=load(PRES/'models_lock.json')
    lm=load(MID/'models_lock.json')
    assert base_digest==lp['seeds'][str(seed)]['parent_state_sha']==lm['sources'][str(seed)]['base_state_hash']
    assert sha(D/f'student_support/expanded_KD_{seed}.pt')==lm['sources'][str(seed)]['base_sha']
    outputs={'original':base}
    for name in ('block_ce','midpoint','replay'):
        file=(MID if name=='block_ce' else PRES)/f'{name}_s{seed}.pt'
        if name=='block_ce': expected=next(r['sha'] for r in lm['trained'] if r['seed']==seed and r['arm']==name)
        else:expected=lp['artifacts'][file.name]
        assert sha(file)==expected
        net=copy.deepcopy(base).eval()
        net.load_state_dict(torch.load(file,map_location='cpu',weights_only=True))
        assert sum(p.numel() for p in net.parameters())==443528
        outputs[name]=net
    return outputs


@torch.inference_mode()
def main():
    st.setup()
    meta=load(LEG/'receipt.json')
    for name,h in meta['output_hashes'].items():assert sha(LEG/name)==h
    expected=rows(LEG/'scores.csv');exp_services=rows(LEG/'services.csv')
    sites=list(old.load_inputs())
    for site,x,y,archive_sha in sites:assert archive_sha==meta['inputs'][site]
    purchase,_,_,_=w44()
    w44_keys=np.unique(keys(purchase))
    sitekeys={site:keys(x) for site,x,_,_ in sites}
    overlap=dict(cross_site_unique_ppi=int(len(np.intersect1d(sitekeys['Tehran'],sitekeys['Technion']))),by_seed={})
    scores=[];services=[];changes=[];source_locks={k:sha(v) for k,v in {
        'student':D/'student_support/lock.json','w44':MID/'models_lock.json',
        'preserve':PRES/'models_lock.json','legacy':LEG/'receipt.json','scope':OUT/'PLAN.md',
        'shared_external_loader':LEG/'compare.py'}.items()}
    previous_overlap=rows(D/'teacher/overlap/exact.csv')
    for seed in (301,302):
        rp=PRES/f'replay_inputs_s{seed}.npz'
        assert sha(rp)==load(PRES/'models_lock.json')['seeds'][str(seed)]['source']['file_sha']
        with np.load(rp) as z:rp_keys=np.unique(keys(z['X']))
        xbank,ybank,idbank,_,_,_=st.bank(seed)
        assert st.sha_array(idbank)==load(D/f'student_support/final_seed_repeats/t{seed}/source.json')['bank_ids_sha']
        base_keys=np.unique(keys(xbank));del xbank,ybank,idbank
        models=students(seed)
        portable=old.build('expanded_KD',seed)
        overlap['by_seed'][str(seed)]={}
        for site,x,y,archive_sha in sites:
            site_key=sitekeys[site]
            old_e=[r for r in previous_overlap if r['split']==site]
            assert old_e and all(r['source_sha256']==archive_sha for r in old_e)
            exposure=dict(duplicate_within=len(site_key)-len(np.unique(site_key)),matched_purchase=int(np.isin(site_key,w44_keys).sum()),
                matched_replay=int(np.isin(site_key,rp_keys).sum()),matched_original_student_bank=int(np.isin(site_key,base_keys).sum()),
                previous_teacher_reference_max=max(int(r['exact_ppi']) for r in old_e),previous_teacher_references=len(old_e),
                original_bank_unique=len(base_keys),replay_inputs=len(rp_keys))
            overlap['by_seed'][str(seed)][site]=exposure
            use=(~np.isin(site_key,rp_keys)) & (~np.isin(site_key,w44_keys)) & (~np.isin(site_key,base_keys))
            p0=portable(x)[0].argmax(1)
            pred={name:st.rc.infer(net,x).argmax(1) for name,net in models.items()}
            np.testing.assert_array_equal(p0,pred['original'])
            tags=[('all',np.ones(len(y),bool))]
            if not use.all():tags.append(('exclude_exposure',use))
            for subset,keep in tags:
                yy=y[keep];cnt=np.bincount(yy,minlength=20);active=cnt>0
                truth0=pred['original'][keep]==yy
                for name,p in pred.items():
                    hit=p[keep]==yy
                    hitc=np.bincount(yy[hit],minlength=20)
                    line=dict(site=site,subset=subset,seed=seed,student=name)
                    rv=dict(n=len(yy),observed=int(active.sum()),correct=int(hit.sum()),sample_accuracy=100*hit.mean(),
                            observed_recall=100*(hitc[active]/cnt[active]).mean())
                    if subset=='all' and name=='original':
                        prev=next(r for r in expected if r['site']==site and int(r['seed'])==seed and r['decision']=='raw' and r['model']=='student')
                        assert int(prev['correct'])==rv['correct']
                        np.testing.assert_allclose(rv['observed_recall'],100*float(prev['observed_recall']),atol=1e-10)
                    scores.append(dict(**line,**rv))
                    changes.append(dict(**line,n=len(yy),same_prediction=int((p[keep]==pred['original'][keep]).sum()),
                        both_correct=int((hit&truth0).sum()),gained=int((hit&~truth0).sum()),
                        lost=int((~hit&truth0).sum()),both_wrong=int((~hit&~truth0).sum())))
                    for j in np.flatnonzero(active):
                        cl=names('mixed20')[j]
                        if subset=='all' and name=='original':
                            rr=next(r for r in exp_services if r['site']==site and int(r['seed'])==seed and r['model']=='student'
                                    and r['decision']=='raw' and r['service']==cl)
                            assert int(rr['n'])==cnt[j] and int(rr['correct'])==hitc[j]
                        services.append(dict(**line,service=cl,n=int(cnt[j]),correct=int(hitc[j]),recall=100*hitc[j]/cnt[j]))
    for name,tab in [('scores',scores),('services',services),('paired',changes)]:table(OUT/f'{name}.csv',tab)
    dump(OUT/'receipt.json',dict(completed=datetime.now(timezone.utc).isoformat(),source_locks=source_locks,inputs=meta['inputs'],
        overlap=overlap,original_argmax_differences=0,code=sha(Path(__file__)),
        outputs={p:sha(OUT/p) for p in ('scores.csv','services.csv','paired.csv')}))


if __name__=='__main__':main()
