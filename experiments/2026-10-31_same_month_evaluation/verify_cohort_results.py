"""Independent metric checks for the two newly evaluated cohorts; no inference."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score, recall_score

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]

def sha(path):
    with path.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()

def verify(cohort):
    folder=HERE/cohort
    d=json.loads((folder/'results.json').read_text())
    p=json.loads((folder/'protocol.json').read_text())
    assert d['completed'] and p['cohort']==cohort
    assert d['protocol_sha256']==sha(folder/'protocol.json')
    assert d['runtime']['script_sha256']==sha(HERE/'evaluate_cohorts.py')
    assert p['january_dataset_sha256']==sha(folder/'january_holdout.npz')
    assert len(d['records'])==180 and len(d['aggregates'])==36
    expected={(f'M{i}',s)for i in range(6)for s in range(201,206)}
    assert {(r['model'],r['seed'])for r in d['parity']}==expected
    assert len(d['parity'])==30
    C=len(d['classes'])
    with np.load(folder/'january_holdout.npz',allow_pickle=False)as z:data=dict(z)
    assert np.bincount(data['y'],minlength=C).tolist()==p['january_sampling']['selected_support']
    checks=[]
    for model,seed in sorted(expected):
        rr=[r for r in d['records']if(r['model'],r['seed'],r['month'])==(model,seed,'202501')]
        assert len(rr)==2
        with np.load(ROOT/rr[0]['source_prediction'],allow_pickle=False)as z:pred=dict(z)
        assert np.array_equal(data['id'],pred['id']) and np.array_equal(data['y'],pred['y'])
        for r in rr:
            assert sha(ROOT/r['source_prediction'])==r['prediction_sha256']
            mask=np.ones(len(data['y']),bool)if r['group']=='nonoverlap'else data['unique_nonconflicting']
            y,pr=pred['y'][mask],pred['predicted_label'][mask]
            support=np.bincount(y,minlength=C)
            assert support.min()>0
            errors=[]
            for scope in ['uniform','april_prior']:
                weights=np.array(r[scope]['class_prior'])[y]/support[y]
                actual=f1_score(y,pr,labels=np.arange(C),average='macro',sample_weight=weights,zero_division=0)
                err=abs(actual-r[scope]['macro_f1']);assert err<1e-12
                errors.append(float(err))
                assert abs(recall_score(y,pr,labels=np.arange(C),average='macro')-r[scope]['macro_recall'])<1e-12
            checks.append(dict(model=model,seed=seed,group=r['group'],max_weighted_macro_f1_difference=max(errors)))
    for a in d['aggregates']:
        rr=sorted([r for r in d['records']if(r['model'],r['month'],r['group'])==(a['model'],a['month'],a['group'])],key=lambda r:r['seed'])
        assert len(rr)==5
        for scope in ['uniform','april_prior']:
            vals=[r[scope]['macro_f1']for r in rr]
            assert np.isclose(np.mean(vals),a[scope+'_macro_f1']['mean'],rtol=0,atol=1e-12)
    out=dict(passed=True,cohort=cohort,classes=C,models=30,new_training_runs=0,
        independent_sklearn_weighted_metrics=checks,parity_n=sum(r['n']for r in d['parity']),
        all_parity_labels_match=all(r['label_agreement']==1 for r in d['parity']),
        maximum_parity_true_logp_error=max(r['max_true_logp_absolute_error']for r in d['parity']),
        january_higher_than_both_months_count=sum(all(next(v for v in d['paired']if(v['model'],v['contrast'])==(m,'January_minus_'+mo))['values'][s-201]>0 for mo in ['202504','202505'])for m,s in expected),
        results_sha256=sha(folder/'results.json'),protocol_sha256=sha(folder/'protocol.json'))
    assert out['all_parity_labels_match']
    (folder/'verification.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps({k:v for k,v in out.items()if k!='independent_sklearn_weighted_metrics'}))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--cohort',required=True,choices=['google_included20','non_google13'])
    verify(parser.parse_args().cohort)
