"""Check exact baseline reproduction and independent sklearn metric calculation."""
from pathlib import Path
import json,hashlib
import numpy as np
import torch
from sklearn.metrics import f1_score
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    protocol=json.loads((HERE/'protocol.json').read_text());summary=json.loads((HERE/'summary.json').read_text());ev=json.loads((HERE/'evaluation/results.json').read_text())
    assert len(ev['records'])==495 and len(list((HERE/'evaluation').glob('*/*/*/metrics.json')))==495
    assert json.loads((HERE/'cpu_benchmark.json').read_text())['models']==165
    assert json.loads((HERE/'runtime_release.json').read_text())['released']
    reproduced=[];independent=[];input_hashes={};weight_checks=[]
    ties=json.loads((HERE/'baseline_near_ties.json').read_text());explained={(r['cohort'],r['month'],r['seed']):r for r in ties}
    assert all(r['checkpoint_weights_identical']and max(r['cpu_margin'])<1e-6 for r in ties)
    for co,c in protocol['cohorts'].items():
        C=len(c['classes'])
        for seed in protocol['seeds']:
            oldref=next(r for r in protocol['baseline_references'][co]if(r['model'],r['seed'])==('M3',seed))
            oldcp=torch.load(ROOT/oldref['checkpoint'],weights_only=True,map_location='cpu')
            newcp=torch.load(HERE/'recovered'/co/f'baseline_s{seed}'/'best.pt',weights_only=True,map_location='cpu')
            assert set(oldcp['model'])==set(newcp['model'])and all(torch.equal(t,oldcp['model'][k])for k,t in newcp['model'].items())
            weight_checks.append(dict(cohort=co,seed=seed,weights_identical=True))
        for mo in ['202501','202504','202505']:
            path=HERE/'evaluation_inputs'/f'{co}_{mo}.npz';input_hashes[path.name]=sha(path);d=np.load(path)
            old=np.load(ROOT/'experiments/2026-11-01_flow_diagnosis/evaluation_joins'/f'{co}_{mo}.npz')
            assert np.array_equal(d['id'],old['id'])and np.array_equal(d['y'],old['y'])
            for i,seed in enumerate(protocol['seeds']):
                pred=np.load(HERE/'evaluation'/co/mo/f'baseline_s{seed}'/'predictions.npz')['predicted_label'];diff=int((pred!=old['predictions'][3,i]).sum());assert diff==len(explained.get((co,mo,seed),{}).get('ids',[]))
                if diff:assert old['id'][pred!=old['predictions'][3,i]].tolist()==explained[co,mo,seed]['ids']
                reproduced.append(dict(cohort=co,month=mo,seed=seed,n=len(pred),different=diff))
            for v in ['baseline','size_embedding','full_stats']:
                q=HERE/'evaluation'/co/mo/f'{v}_s201';r=json.loads((q/'metrics.json').read_text());pred=np.load(q/'predictions.npz')['predicted_label'];counts=np.bincount(d['y'],minlength=C);w=1/counts[d['y']]
                natural=f1_score(d['y'],pred,labels=np.arange(C),average='macro',zero_division=0);equal=f1_score(d['y'],pred,labels=np.arange(C),average='macro',sample_weight=w,zero_division=0)
                assert abs(natural-r['macro_f1'])<1e-10 and abs(equal-r['uniform_macro_f1'])<1e-9
                independent.append(dict(cohort=co,month=mo,variant=v,natural_error=abs(natural-r['macro_f1']),equal_error=abs(equal-r['uniform_macro_f1'])))
    probe=json.loads((HERE/'size_sensitivity.json').read_text());assert len(probe['records'])==30 and all(r['full_evaluation_label_agreement']==1 for r in probe['records'])
    report=dict(completed=True,baseline_reproductions=reproduced,baseline_weight_checks=weight_checks,near_tie_exceptions=ties,baseline_different_labels=sum(r['different']for r in reproduced),baseline_labels_compared=sum(r['n']for r in reproduced),independent_sklearn_checks=independent,evaluation_input_sha256=input_hashes,max_cpu_mps_logit_error=max(r['cpu_mps_logit_max_error']for r in ev['records']),sensitivity_original_reproduced=True)
    (HERE/'final_verification.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items()if k not in ['baseline_reproductions','independent_sklearn_checks','evaluation_input_sha256','baseline_weight_checks','near_tie_exceptions']}))
if __name__=='__main__':main()
