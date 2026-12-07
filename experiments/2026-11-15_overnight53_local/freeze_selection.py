"""Freeze explicitly chosen final candidates before any test scoring."""
import argparse
from datetime import datetime,timezone
from evaluate import *


def selected_record(name):
    run=HERE/'runs'/name
    if not run.exists():run=HERE/'ensembles'/name
    assert (run/'complete.json').exists(),name
    folder=HERE/'full_selection'/name
    decision=json.loads((folder/'selection.json').read_text())['selected']
    score=decision['macro_f1'];bias=folder/'selected_bias.json';kind='class'
    length=folder/'length_selection.json'
    if length.exists():
        q=json.loads(length.read_text())['selected']
        if q['macro_f1']>score+1e-12:
            score=q['macro_f1'];bias=folder/'length_bias.json';kind='length'
    assert bias.exists()
    return dict(run=name,run_path=str(run),checkpoint_sha256=sha(checkpoint(run)),
        bias_file=str(bias),bias_sha256=sha(bias),data_manifest_sha256=sha(DATA/'manifest.json'),
        selection_macro_f1=score,decision=kind)


def main():
    p=argparse.ArgumentParser();p.add_argument('--no-ipt',required=True);p.add_argument('--with-ipt',required=True)
    p.add_argument('--single-no');p.add_argument('--single-with');p.add_argument('--compare',nargs='*',default=[])
    p.add_argument('--reason',required=True);a=p.parse_args()
    out=HERE/'frozen_selection.json'
    assert not out.exists(),'Frozen selection is immutable'
    assert not list((HERE/'full_test').glob('*/metrics.json')),'Test results already exist'
    primary=dict(no_ipt=a.no_ipt,with_ipt=a.with_ipt)
    singles={k:v for k,v in [('single_no_ipt',a.single_no),('single_with_ipt',a.single_with)] if v}
    names=list(dict.fromkeys([*primary.values(),*singles.values(),*a.compare]))
    records=[selected_record(n) for n in names]
    ablations=[]
    for rec in records:
        if rec['run'].startswith('base_'):
            prior=Path(rec['run_path'])/'best_metrics.json'
            ablations.append(dict(run=rec['run'],variants=['raw_argmax','training_prior','selected_decision'],
                prior_file=str(prior),prior_sha256=sha(prior)))
    for role,name in {**primary,**singles}.items():
        rec=next(r for r in records if r['run']==name)
        cfg=json.loads((Path(rec['run_path'])/'protocol.json').read_text())
        expected='no_ipt' if role.endswith('no_ipt') else 'with_ipt'
        assert cfg['arm']==expected,(role,name,cfg['arm'])
    dump(out,dict(created_utc=datetime.now(timezone.utc).isoformat(),primary=primary,singles=singles,
        reason=a.reason,candidates=records,
        metric='Unweighted mean of 53 class F1 values on all natural-frequency test rows; zero_division=0',
        cohort='All 12 months mixed, label-blind exact canonical SIZE/DIR input-group holdout',
        test_not_scored_at_freeze=True,
        calibration_ablations=ablations,
        stress_conditions=dict(base=['clean','scale0.25','scale0.5','scale2','scale4','flow_lognormal0.5','packet_lognormal0.5','packet_lognormal1'],
            measurement=['clean','scale0.25_roundms','scale4_roundms','additive_ms0.5','additive_ms2','additive_ms10']),
        stress_reason='Before any final test scoring, sufficient remaining runtime allowed the full 8+6 conditions already explored on selection probes. No-IPT outputs may reuse clean results only after architecture/input invariance and 4096-row actual-forward checks.',
        source_sha256={p:sha(HERE/p) for p in ['core.py','evaluate.py','stress.py','bundle_predict.py']},
        rule='Do not select a new model, bias, threshold or blend weight after observing test results.'))
    print(json.dumps(dict(frozen=str(out),primary=primary,candidates=len(names)),ensure_ascii=False))


if __name__=='__main__':main()
