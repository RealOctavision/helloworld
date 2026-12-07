"""Aggregate the fixed 500ms training-by-score comparison; no fitting."""
import csv,hashlib,json,statistics
from pathlib import Path

ROOT=Path(__file__).resolve().parent/'current_runtime_results'
READ=lambda p:json.loads(p.read_text())
SHA=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest()


def main():
    out=ROOT/'deadline500_training_score_comparison';out.mkdir(exist_ok=True)
    controls=READ(ROOT/'deadline500_entropy_control/summary.json');assert controls['status']=='stage_complete'
    rows=[];sources={}
    for seed in [42,43,44]:
        dp=ROOT/('deadline_teacher_500ms_adaptation' if seed==42 else f'deadline_teacher_500ms_seed_confirmation/seed{seed}')/'summary.json'
        ep=ROOT/f'deadline_teacher500_entropy/seed{seed}/summary.json';cp=ROOT/f'deadline500_entropy_control/seed{seed}/summary.json'
        direct=READ(dp);entropy=READ(ep);control=READ(cp)
        assert all(s['status']=='stage_complete' and len(s['rows'])==4 for s in [direct,entropy,control])
        assert entropy['plan']['summary_sha256']==SHA(dp) and control==controls['seeds'][str(seed)]
        for p in [dp,ep,cp]:sources[str(p.relative_to(ROOT))]=SHA(p)
        for a,b in zip(direct['rows'],entropy['rows']):
            assert a['cohort']==b['cohort'] and a['groups']['all']['metrics']==b['groups']['msp']['all']['metrics']
        for training,study in [('1000ms',control),('500ms',entropy)]:
            for r in study['rows']:
                for score in ['msp','entropy']:
                    g=r['groups'][score]['all'];m=next(x for x in g['matched'] if x['target_known_retention']==.9)
                    rows.append(dict(seed=seed,training=training,score=score,cohort=r['cohort'],period='2022_Week47' if r['cohort']=='QUIC22_Week47' else '2025_MarchMay',
                        f1=g['metrics']['natural']['macro_f1'],known_retention=g['operating']['known_coverage'],fixed_named_far=g['breakdown']['named_unknown_apps']['accept_rate'],named_far90=m['named_false_accept'],
                        fixed_accepted_known_accuracy=g['operating']['accepted_known_accuracy'],accepted_known_accuracy90=m['accepted_known_accuracy']))
    assert len(rows)==48
    metrics=['f1','known_retention','fixed_named_far','named_far90','fixed_accepted_known_accuracy','accepted_known_accuracy90'];means=[];paired=[]
    for period in ['2025_MarchMay','2022_Week47']:
        for training in ['1000ms','500ms']:
            for score in ['msp','entropy']:
                group=[r for r in rows if (r['period'],r['training'],r['score'])==(period,training,score)]
                means.append(dict(period=period,training=training,score=score,conditions=len(group),**{k:statistics.mean(r[k] for r in group) for k in metrics}))
        for seed in [42,43,44]:
            for score in ['msp','entropy']:
                groups={t:[r for r in rows if (r['period'],r['seed'],r['score'],r['training'])==(period,seed,score,t)] for t in ['1000ms','500ms']}
                assert len(groups['1000ms'])==len(groups['500ms']) and groups['1000ms']
                paired.append(dict(period=period,seed=seed,score=score,delta_500minus1000_pp={k:100*(statistics.mean(r[k] for r in groups['500ms'])-statistics.mean(r[k] for r in groups['1000ms'])) for k in metrics}))
    tradeoffs=[]
    for period in ['2025_MarchMay','2022_Week47']:
        group={score:[r for r in rows if (r['period'],r['training'],r['score'])==(period,'1000ms',score)] for score in ['msp','entropy']}
        loss={score:dict(known=statistics.mean(1-r['known_retention']*r['fixed_accepted_known_accuracy'] for r in values),outside=statistics.mean(r['fixed_named_far'] for r in values)) for score,values in group.items()}
        delta_known=loss['entropy']['known']-loss['msp']['known'];outside_gain=loss['msp']['outside']-loss['entropy']['outside']
        assert delta_known>0 and outside_gain>0
        boundary=delta_known/(delta_known+outside_gain)
        assert abs((1-boundary)*delta_known-boundary*outside_gain)<1e-12
        tradeoffs.append(dict(period=period,components=loss,equal_cost_break_even_named_outside_fraction=boundary,
            expected_error_scenarios=[dict(named_outside_fraction=q,**{score:(1-q)*v['known']+q*v['outside'] for score,v in loss.items()}) for q in [.01,.05,.1,.2,.5]]))
    summary=dict(status='stage_complete',rows=rows,means=means,paired_seed_deltas=paired,fixed_threshold_equal_error_cost_tradeoff=tradeoffs,source_sha256=sources,reader_sha256=SHA(Path(__file__)),
        protocol='All models evaluated at500ms. Original February-only temperature and per-score threshold. Means equally weight the three seeds and each month, not pooled eventcounts.',
        limits=['Adaptive observed CESNET cohorts and shared initialization lineage/negativepool/validation; three downstream seeds are not three independent datasets.','2022 same-network reverse-period; not a fresh independent deployment test.','Fixed-threshold FAR must be read with retained known coverage; FAR90 is test-label diagnostic, not deployment threshold.',
            'Prior tradeoff is arithmetic under unchanged within-group distributions, excluding background classes, and equal unit cost for known rejection, accepted known misclassification and accepted named-outside. It neither estimates real outside prevalence nor selects a deployment threshold.'])
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    for name,records in [('conditions.csv',rows),('means.csv',means)]:
        with (out/name).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    print(json.dumps(dict(means=means,paired_seed_deltas=paired),indent=2))


if __name__=='__main__':main()
