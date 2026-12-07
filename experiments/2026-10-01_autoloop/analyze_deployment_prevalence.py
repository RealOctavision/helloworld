"""Conditional-rate sensitivity, not a measurement of deployment prevalence."""
import hashlib
import json
from pathlib import Path


def project(known_share, known_coverage, known_accuracy, outside_far):
    if not all(0<=x<=1 for x in [known_share,known_coverage,known_accuracy,outside_far]):
        raise ValueError('Rates must be between zero and one')
    correct=known_share*known_coverage*known_accuracy
    wrong=known_share*known_coverage*(1-known_accuracy)
    outside=(1-known_share)*outside_far
    accepted=correct+wrong+outside
    return dict(accepted_share=accepted,correct_known_share=correct,wrong_known_share=wrong,
        outside_accepted_share=outside,correct_fraction_of_accepted=correct/accepted if accepted else None,
        wrong_known_fraction_of_accepted=wrong/accepted if accepted else None,
        outside_fraction_of_accepted=outside/accepted if accepted else None)


def main():
    root=Path(__file__).parent/'current_runtime_results'
    teacher_path=root/'deadline_teacher_adaptation/summary.json'
    student_path=root/'deadline_student_distillation/summary.json'
    teacher=json.loads(teacher_path.read_text());student=json.loads(student_path.read_text())
    assert teacher['status']==student['status']=='stage_complete'
    pool_paths=[root.parent/'evaluation'/name for name in ['open_set_manifest.json','open_set_202504.json','open_set_202505.json']]
    pools={}
    for path in pool_paths:
        pool=json.loads(path.read_text())
        if pool['month']=='202503':
            known_counts,outside_counts=pool['known_source_counts'],pool['unknown_source_counts']
        else:known_counts,outside_counts=pool['source_counts']['known'],pool['source_counts']['outside']
        known_total,outside_total=sum(known_counts.values()),sum(outside_counts.values())
        background_total=sum(outside_counts[k] for k in ['0','51','52'])
        pools[pool['month']]=dict(known_rows=known_total,outside_rows=outside_total,
            known_share=known_total/(known_total+outside_total),outside_named_share=1-background_total/outside_total)
    candidates=[dict(model=r['label'],month=r['month'],checkpoint_sha256=r['checkpoint_sha256'],groups=r['groups'])
        for r in teacher['rows'] if r['input_mode']=='1000ms']
    candidates += [dict(model=r['config']['name'],month=month,checkpoint_sha256=r['record']['checkpoint_sha256'],groups=d['groups'])
        for r in student['rows'] for month,d in r['months'].items()]
    rows=[]
    for c in candidates:
        group=c['groups']['all'];op=group['operating'];b=group['breakdown']
        background,named=b['background'],b['named_unknown_apps']
        outside_rows=background['rows']+named['rows'];known_rows=b['known']['rows']
        named_fraction=named['rows']/outside_rows
        far=(background['rows']*background['accept_rate']+named['rows']*named['accept_rate'])/outside_rows
        assert abs(far-op['unknown_false_accept'])<1e-12
        p=known_rows/(known_rows+outside_rows)
        observed=project(p,op['known_coverage'],op['accepted_known_accuracy'],far)
        assert abs(observed['accepted_share']-op['coverage'])<1e-12
        cases=[]
        for composition,named_share in [('observed_outside_mix',named_fraction),('all_named_outside',1.)]:
            mixed_far=(1-named_share)*background['accept_rate']+named_share*named['accept_rate']
            for share in [.01,.1,.5,.9]:
                cases.append(dict(known_share=share,outside_composition=composition,outside_named_share=named_share,
                    projected=project(share,op['known_coverage'],op['accepted_known_accuracy'],mixed_far)))
        pool=pools[c['month']]
        pool_far=(1-pool['outside_named_share'])*background['accept_rate']+pool['outside_named_share']*named['accept_rate']
        pool_projection=project(pool['known_share'],op['known_coverage'],op['accepted_known_accuracy'],pool_far)
        rows.append(dict(model=c['model'],month=c['month'],checkpoint_sha256=c['checkpoint_sha256'],
            fixed_threshold=op['threshold'],known_coverage=op['known_coverage'],accepted_known_accuracy=op['accepted_known_accuracy'],
            background_far=background['accept_rate'],named_far=named['accept_rate'],original_cohort_projection=observed,
            source_pool_rates=pool,source_pool_projection=pool_projection,cases=cases))
    output=dict(status='complete',protocol='Reweight fixed-threshold observed conditional rates; no training or new threshold selection.',
        formula='correct accepted fraction = p*known_coverage*accepted_known_accuracy / (p*known_coverage+(1-p)*outside_FAR)',
        assumptions=['Classmixandconditionalacceptance/accuracywithin eachknown/background/namedgroup stayfixed.',
            'Knownshare1%,10%,50%,90% arehypothetical, notmeasureddeploymentprevalence.',
            'Theall-named case keeps theobservedmixturewithinnamedoutsideapps; no newapps,networksorindependentholdout.',
            'Sourcepoolshares refer onlytothequality-filtered XSdatasetcandidatepool, notdeploymentnetworkprevalence; sourcepoolperformanceisestimatedfromsamplegroupconditionalrates.',
            'Seed42only andalreadyobservedMarch/April/May cohorts; no uncertaintyintervalorproductionguarantee.'],
        source_sha256={str(p.relative_to(root.parent)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [teacher_path,student_path,*pool_paths]},
        rows=rows)
    folder=root/'deployment_prevalence';folder.mkdir(exist_ok=True)
    (folder/'summary.json').write_text(json.dumps(output,indent=2)+'\n')
    for share in [.01,.1,.5,.9]:
        values={}
        for model in ['Deadline_teacher_1000ms','Deadline_student_KD_new']:
            cases=[case['projected'] for r in rows if r['model']==model for case in r['cases']
                if case['known_share']==share and case['outside_composition']=='observed_outside_mix']
            values[model]={metric:[round(100*min(c[metric] for c in cases),2),round(100*max(c[metric] for c in cases),2)]
                for metric in ['correct_fraction_of_accepted','outside_fraction_of_accepted']}
        print(share,json.dumps(values))


if __name__=='__main__':
    assert project(.5,.8,.9,.2)['correct_fraction_of_accepted']==.7200000000000001
    assert project(0,.8,.9,.2)['outside_fraction_of_accepted']==1
    assert project(1,.8,.9,.2)['outside_fraction_of_accepted']==0
    assert project(.5,0,.9,0)['correct_fraction_of_accepted'] is None
    main()
