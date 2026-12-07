"""Cross-check conditional compact choices on common populations and summarize reproducibility inputs."""
import importlib.metadata
import os
import platform
import sys
import numpy as np
import torch
from sklearn.metrics import f1_score

from shared import HERE,ROOT,RESEARCH,Q1,SOURCE,SEEDS,DEV,replay,metrics,save_json,save_csv,setup
from selection import timestamp,MONTHS,TEACHER_PARAMS
from evaluate import population,files,pred_from,f_from_cm,predict,NAMES
from dual import load_encoder
from tiny_recovery import Recovered

def parsed(d,s):
    row=replay.read(d/'lock.json')['arms']['selected']
    one=row['seeds'][str(s)]
    p=d/one['path']
    assert replay.sha(p)==one['sha256']
    q=torch.load(p,map_location='cpu',weights_only=True)
    if d.name=='dual': model=load_encoder(q)
    else:
        model=Recovered(q['active']);model.load_state_dict(q['state']);model.eval()
    return p,model


def run():
    # Date clusters and exact exposure masks are paired across all comparison arms.
    choices=[HERE/key for key in ('dual','tiny_recovery') if (HERE/key/'receipt.json').exists()]
    result=[]; classes=[]; probes=[]
    for m in MONTHS:
        d=population(m);day,idx=np.unique(d['day'],return_inverse=True)
        draw=np.random.default_rng(20261107).multinomial(len(day),np.ones(len(day))/len(day),2000)
        for s in SEEDS:
            p,j=files(m,s);rec=replay.read(j)
            assert replay.sha(p)==rec['predictions_sha256']
            with np.load(p) as z:
                np.testing.assert_array_equal(z['id'],d['id'])
                base={a:pred_from(z,rec,a) for a in ('teacher','prefix3','cnn33','representative','tiny_representative')}
            for folder in choices:
                cp,model=parsed(folder,s)
                with np.load(folder/f'{m}_s{s}_pred.npz') as z:
                    np.testing.assert_array_equal(z['id'],d['id'])
                    yhat=z[cp.name].astype('i8')
                probe=np.unique(np.r_[np.concatenate([np.flatnonzero(d['y']==c)[:5] for c in range(20)]),
                                   np.random.default_rng(20261109+s).choice(len(yhat),512,replace=False)])
                mism=int(np.sum(predict(model,d['X'][probe])!=yhat[probe]))
                if mism>1: raise AssertionError((m,s,folder.name,mism))
                probes.append(dict(month=m,seed=s,model=folder.name,comparison_rows=len(probe),switches=mism,
                                   checkpoint_sha256=replay.sha(cp),prediction_sha256=replay.sha(folder/f'{m}_s{s}_pred.npz')))
                for exp,mask in d['masks'].items():
                    y=d['y'][mask].astype('i8');w=d['weight'][mask];dd=idx[mask]
                    preds={**base,folder.name:yhat}
                    sample={}
                    for a,vals in preds.items():
                        v=vals[mask]
                        byday=np.bincount((dd*20+y)*20+v,weights=w,minlength=len(day)*400).reshape(-1,20,20)
                        cm=byday.sum(0)
                        sample[a]=(f_from_cm(cm),f_from_cm(np.einsum('br,rij->bij',draw,byday,optimize=True)))
                        if a!=folder.name: continue
                        normal=cm/cm.sum(1)[:,None]
                        score=f_from_cm(cm);uniform=f_from_cm(normal);acc=100*cm.trace()/cm.sum()
                        library=100*f1_score(y,v,labels=np.arange(20),average='macro',sample_weight=w,zero_division=0)
                        np.testing.assert_allclose(library,score,atol=1e-9)
                        if exp=='raw':
                            for k,service in enumerate(NAMES):
                                tp=cm[k,k];support=cm[k].sum();prior=cm[:,k].sum()
                                classes.append(dict(month=m,seed=s,arm=a,service=service,n=int((y==k).sum()),weighted_n=support,
                                    true_positive=tp,false_positive=prior-tp,false_negative=support-tp,
                                    recall=100*tp/support,natural_f1=200*tp/(support+prior),uniform_f1=200*normal[k,k]/(normal[k].sum()+normal[:,k].sum())))
                    selfscore,sb=sample[folder.name]
                    for other in base:
                        ref,rb=sample[other]
                        delta=selfscore-ref
                        lo,hi=np.quantile(sb-rb,[.025,.975])
                        result.append(dict(month=m,seed=s,arm=folder.name,exposure=exp,comparison=other,n=mask.sum(),
                            natural=selfscore,uniform=uniform,accuracy=acc,diff_pp=delta,paired_day_q025_pp=lo,
                            paired_day_q975_pp=hi,paired_day_q05_pp=np.quantile(sb-rb,.05)))
    if choices:
        save_csv(HERE/'conditional_sensitivity.csv',result)
        save_csv(HERE/'conditional_services.csv',classes)
        save_csv(HERE/'conditional_parity.csv',probes)
    # The live cross-lane comparison is regenerated when neighboring frozen results arrive.
    # Hash experiment designs and inputs here and put the finished report hashes in its publication receipt.
    designs=[p for p in HERE.glob('*.md') if p.name not in ('RESULTS.md','STUDENT_CHOICES.md')]
    artifacts=[*HERE.glob('*.py'),*HERE.glob('*.sh'),*designs,HERE/'confirm_lock.json',HERE/'core_lock.json',
         HERE/'audit/ready.json',HERE/'results/receipt.json',HERE/'early_gate/locked.json',HERE/'deployment/receipt.json']
    for pattern in ['deployment/crossed_receipt.json','restarts/receipt.json','dual/receipt.json','tiny_recovery/receipt.json','conditional_*.csv']:
        artifacts+=list(HERE.glob(pattern))
    source=[SOURCE/'replay_core.py',Q1.parent/'common.py',Q1.parent/'serving.py',Q1.parent/'tree.py',
            ROOT/'experiments/2026-11-05_autonomous_research/e9/models.py',ROOT/'research/2026-09-22_plan_support/models/30pktTCNET_256_CESNET_QUIC22_Week46_Domains.pth',
            RESEARCH/'factorized_control/fit.py',RESEARCH/'factorized_control/factor_model.py',
            ROOT/'side_experiments/2026-11-05_google20_round2/student_tree/round_tree.py',
            ROOT/'side_experiments/2026-11-05_google20_round2/student_tree/phase_features.so',
            ROOT/'side_experiments/2026-11-05_google_teacher_student/student_tree/tree_student.py',
            ROOT/'side_experiments/2026-11-05_google_teacher_student/student_tree/walk.so']
    packages={}
    for name in ('torch','numpy','scipy','scikit-learn','cesnet-models'):
        try:packages[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:packages[name]=None
    save_json(HERE/'final_audit.json',dict(utc=timestamp(),python=sys.version,platform=platform.platform(),packages=packages,
        cpu_threads=torch.get_num_threads(),nnpack_enabled=torch._C._get_nnpack_enabled(),
        code_and_receipts={str(p.relative_to(ROOT)):replay.sha(p) for p in artifacts+source if p.exists()},
        official_reference_rows=[376282,362336,65270],seeds=list(SEEDS),
        conditional_prediction_replay=probes,
        figure_references="Primary raw scores, weights, strict masks and UTC-boundary sensitivity all use the common ID/order verified by evaluate.py; empirical independent network generalization is measured by the separate external lane."))


if __name__=='__main__': setup();run()
