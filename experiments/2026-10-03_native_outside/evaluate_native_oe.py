"""Read the last native-OE model with registered primary and secondary gates.

Only D and the missing B/C new-native outputs are forwarded. February-only D
calibration is frozen before any new development scores or decisions are read.
"""
from datetime import datetime, timezone
from pathlib import Path
import copy
import json
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / '2026-10-03_recalibration'))
import execute as calibration

r, prior, restricted = calibration.r, calibration.prior, calibration.restricted
write, relative = calibration.write, calibration.relative
now = lambda: datetime.now(timezone.utc).isoformat()
CONTRASTS = [('B','C'), ('B','D'), ('C','D'), ('B_cal','C_cal'),
             ('B_cal','D_cal'), ('C_cal','D_cal'), ('D','D_cal')]


def added_guard(outputs, criterion, source_arm='B', before='C', after='D'):
    old = [x for x in outputs['native']['rows'] if x['split']=='development']
    new = [x for x in outputs['new_native']['rows'] if x['split']=='development']
    unknown_groups = dict(old_native=[x for x in old if x['y']<0],
        new_OE_services=[x for x in new if x['y']<0 and x['service']!='bing'],
        new_Bing=[x for x in new if x['y']<0 and x['service']=='bing'],
        **{name:[x for x in outputs[name]['rows'] if x['y']<0]
           for name in ['202505','QUIC22_Week47']})
    assert [len(v) for v in unknown_groups.values()] == [6,6,2,256,256]
    unknown = {}
    for name, rows in unknown_groups.items():
        a, b = prior.count(rows,before)['unknown_accepts'], prior.count(rows,after)['unknown_accepts']
        unknown[name] = dict(n=len(rows), before=a, after=b, delta=b-a,
            baseline_all_rejected=a==0, informative_for_improvement=a>0)
    known = {}
    for name, rows in [('old_native',old),('new_native',new)]:
        a, b = prior.count(rows,before), prior.count(rows,after)
        known[name] = dict(n=a['known'], before=a, after=b,
            correct_accept_delta=b['correct_accepts']-a['correct_accepts'],
            argmax_delta=b['argmax_correct']-a['argmax_correct'])
    services = sorted({x['service'] for x in new if x['y']>=0})
    class_gains = {name:prior.count([x for x in new if x['service']==name],after)['correct_accepts']-
        prior.count([x for x in new if x['service']==name],source_arm)['correct_accepts'] for name in services}
    fresh_gain = prior.count(new,after)['correct_accepts']-prior.count(new,source_arm)['correct_accepts']
    native_keys = ['old_native','new_OE_services','new_Bing']
    strict = [name for name in native_keys if unknown[name]['delta']<0]
    checks = dict(no_unknown_increase_in_any_of_five_cohorts=all(x['delta']<=0 for x in unknown.values()),
        strict_unknown_decrease_in_at_least_one_native_cohort=bool(strict),
        old_and_new_native_correct_accept_loss_at_most_one=all(x['correct_accept_delta']>=-1 for x in known.values()),
        old_and_new_native_argmax_loss_at_most_one=all(x['argmax_delta']>=-1 for x in known.values()),
        new_native_gain_over_source_control_at_least_two=fresh_gain>=2,
        new_native_net_gains_over_source_control_in_at_least_two_classes=sum(x>0 for x in class_gains.values())>=2)
    all_zero = all(unknown[name]['baseline_all_rejected'] for name in native_keys)
    passed = all(checks.values())
    return dict(before=before,after=after,source_control=source_arm,criteria=criterion,
        status='passed' if passed else ('inconclusive_no_native_baseline_accepts' if all_zero else 'failed'),
        passed=passed,checks=checks,unknown_groups=unknown,known_groups=known,
        strict_native_improvement_groups=strict,all_native_baselines_reject_everything=all_zero,
        new_native_correct_accept_gain_over_source_control=fresh_gain,
        new_native_class_gains_over_source_control=class_gains)


def summarize(name, out):
    rows = out['rows']
    arms = list(rows[0]['models'])
    assert all(list(row['models'])==arms for row in rows)
    groups = {'all':rows}
    for key in ['split','service','role','workload']:
        for value in sorted({x[key] for x in rows}):
            groups[key+'='+value] = [x for x in rows if x[key]==value]
    if name in ['native','new_native']:
        for split in ['train','development']:
            for service in sorted({x['service'] for x in rows}):
                groups[f'{split}/{service}'] = [x for x in rows if x['split']==split and x['service']==service]
        out['session_groups'] = {sid:dict(split=rs[0]['split'],service=rs[0]['service'],n=len(rs),
            counts={arm:prior.count(rs,arm) for arm in arms})
            for sid in sorted({x['capture_id'] for x in rows})
            for rs in [[x for x in rows if x['capture_id']==sid]]}
    out['summaries'] = {group:{arm:prior.count(rs,arm) for arm in arms} for group,rs in groups.items()}
    out['paired'] = {group:{f'{a}_to_{b}':prior.paired(rs,a,b) for a,b in CONTRASTS} for group,rs in groups.items()}


def main():
    started = time.perf_counter()
    plan_path = HERE/'plan.json'
    plan = r.READ(plan_path)
    assert plan['status']=='registered_before_training' and plan['steps']==100
    sources = dict(plan['sources_sha256'])
    paths = {key:r.ROOT/value for key,value in plan['paths'].items()}

    def verify(path, digest):
        assert r.sha256(path)==digest, f'Changed source: {path}'
        sources[relative(path)] = digest

    for rel,digest in sources.items():
        assert r.sha256(r.ROOT/rel)==digest, f'Changed registered source: {rel}'
    assert paths['evaluator'].resolve()==Path(__file__).resolve()
    assert sources[relative(Path(__file__))]==r.sha256(Path(__file__))
    for path in paths.values():
        assert relative(path) in sources, f'Unregistered dependency: {path}'
    design, original_design, base, ready, protocol = [r.READ(paths[key]) for key in
        ['design','original_design','base_readout','data_readiness','protocol']]
    assert ready['status']=='ready_for_execution_registration'
    assert not any(ready['train_development_collisions'].values())
    assert not any(ready['contradictory_training_inputs'].values())
    assert not ready['model_scores_read_for_admission']
    assert plan['added_OE_value_guard']==design['added_OE_value_guard']
    assert base['status']=='recalibrated_development_evaluation_complete'
    assert base['original_failures_preserved'] and not base['policy_adopted'] and not base['test_readout_performed']
    for rel,digest in base['sources_sha256'].items():
        verify(r.ROOT/rel,digest)
    verify(r.ROOT/base['calibration_path'],base['calibration_sha256'])
    classes,old = protocol['class_order'],protocol['seeds']['42']['calibration']
    assert old==base['old_calibration'] and classes==base['class_order']
    original_plan = r.READ(paths['original_training_plan'])
    assert plan['project_criterion']==original_plan['advance_criterion']
    folder = HERE/plan['output_dir']
    summary = r.READ(folder/'summary.json')
    assert summary['status']=='complete' and set(summary['arms'])=={'D'}
    identity,metrics = summary['identity'],summary['arms']['D']
    assert identity['plan_sha256']==r.sha256(plan_path)
    assert identity['trainer_sha256']==r.sha256(paths['trainer'])
    assert identity['original_schedule_sha256']==r.sha256(paths['original_schedule'])
    verify(folder/'native_oe_schedule.npz',identity['native_oe_schedule_sha256'])
    verify(folder/'training_register.json',identity['training_register_sha256'])
    assert r.READ(folder/'metrics.json')==metrics and metrics['identity']==identity
    assert metrics['status']=='complete' and metrics['steps']==100 and metrics['trainable_parameters']==897641
    assert all(metrics[key] for key in ['bn_buffers_unchanged','finite_state','paired_known_rng_exact','first_step_known_loss_exact'])
    checkpoint = r.ROOT/metrics['checkpoint_path']
    assert checkpoint.resolve()==(folder/'last.pt').resolve()
    verify(checkpoint,metrics['checkpoint_sha256'])
    verify(folder/'history.json',metrics['history_sha256'])
    output = folder/'evaluation'
    output.mkdir(exist_ok=False)
    info = protocol['seeds']['42']['models']['original']
    run = r.ROOT/info['run_dir']
    initial,config,_ = r.g.load_run(run.parents[2],run,'cpu')
    assert config.get('drop') is None
    original_summary = r.READ(paths['original_training_summary'])
    models,digests,inference = {},{},[]

    def model_for(arm):
        if arm not in models:
            record = metrics if arm=='D' else original_summary['arms'][arm]
            path = r.ROOT/record['checkpoint_path']
            verify(path,record['checkpoint_sha256'])
            model = copy.deepcopy(initial)
            model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True),strict=True)
            model.eval().requires_grad_(False)
            assert not any(x.training for x in model.modules())
            assert sum(x.numel() for x in model.parameters())==897641
            models[arm],digests[arm] = model,calibration.parameter_digest(model)
        return models[arm]

    def forward(arm,name,raw,batch,ids,y):
        began = time.perf_counter()
        model = model_for(arm)
        x = torch.from_numpy(r.runner.clip(raw))
        logits = torch.cat([model(x[i:i+batch]) for i in range(0,len(x),batch)])
        assert logits.shape==(len(x),20) and logits.dtype==torch.float32 and torch.isfinite(logits).all()
        path = output/f'{arm}_{name}_logits.npz'
        np.savez_compressed(path,id=np.asarray(ids),y=np.asarray(y),logits=logits.numpy())
        inference.append(dict(arm=arm,cohort=name,n=len(x),batch=batch,path=relative(path),sha256=r.sha256(path),seconds=time.perf_counter()-began))
        assert calibration.parameter_digest(model)==digests[arm]
        return logits

    # Fit and save D calibration before acquiring or scoring any new dev logits.
    val = calibration.load_npz(paths['calibration_data'])
    assert len(val['y'])==4000 and np.char.startswith(val['date'],'202502').all()
    assert np.array_equal(np.bincount(val['y'],minlength=20),np.full(20,200))
    assert r.sha256(paths['calibration_data'])==base['calibrations']['B_cal']['calibration_population_sha256']
    logits = forward('D','February',r.cropped(val['X'],500),64,val['id'],val['y'])
    temperature,fit = r.g.temperature_fit(logits,val['y'])
    scores = np.asarray(prior.ranking_scores(logits,temperature)['entropy'])
    gate = float(np.quantile(scores,.1,method='lower'))
    calibrations = copy.deepcopy(base['calibrations'])
    calibrations['D_cal'] = dict(temperature=temperature,accept_threshold=gate,threshold=gate,
        score='entropy',fit=fit,rows=4000,accepted=int((scores>=gate).sum()),known_retention=float((scores>=gate).mean()),
        before_nll=fit['before_nll'],after_nll=fit['after_nll'],argmax_correct=int((logits.argmax(1).numpy()==val['y']).sum()),
        calibration_population_sha256=r.sha256(paths['calibration_data']),checkpoint_sha256=metrics['checkpoint_sha256'],
        target_known_retention=.9,gate_quantile=.1,quantile_method='lower',acceptance_comparator='>=',labels_used='February known only')
    frozen = dict(status='frozen_before_development_readout',frozen_utc=now(),plan_sha256=r.sha256(plan_path),
        arms=calibrations,D_logits=inference[0],model_state_sha256=digests['D'],new_development_read_before_freeze=False,
        primary_calibration=old,secondary_cannot_rescue_primary_failure=True)
    write(output/'frozen_calibration.json',frozen)
    frozen_digest = r.sha256(output/'frozen_calibration.json')
    print(json.dumps(dict(stage='D_calibration_frozen',calibration=calibrations['D_cal'])),flush=True)

    cohorts = {}
    for name,prefix,n in [('native','old',33),('new_native','new',29)]:
        manifest = r.READ(paths[prefix+'_manifest'])
        inputs = calibration.load_npz(paths[prefix+'_inputs'])
        assert manifest['class_order']==classes and manifest['inputs_sha256']==r.sha256(paths[prefix+'_inputs'])
        assert len(manifest['rows'])==n and inputs['X'].shape==(n,3,30) and inputs['X'].dtype==np.int32
        assert np.array_equal(inputs['y'],[x['y'] for x in manifest['rows']])
        ready_rows = [x for x in ready['rows'] if x['cohort']==('old_native' if name=='native' else name)]
        assert [x['id'] for x in ready_rows]==[x['id'] for x in manifest['rows']]
        cohorts[name] = dict(X=inputs['X'],meta=manifest['rows'],batch=1)
    for name in ['202505','QUIC22_Week47']:
        path = r.ROOT/f'experiments/2026-10-01_autoloop/current_runtime_results/deadline_temporal_gate_cpu_cost/{name}_half_pool.npz'
        verify(path,base['sources_sha256'][relative(path)])
        pool = calibration.load_npz(path)
        assert len(pool['y'])==512 and (pool['y']<0).sum()==256
        meta = [dict(id=f'{name}/{str(i)}',y=int(y),service=classes[y] if y>=0 else 'cached_unknown',
            role='cached_connection',split='source_reference',workload='source_reference') for i,y in zip(pool['id'],pool['y'])]
        cohorts[name] = dict(X=r.cropped(pool['X'],500),meta=meta,batch=64)
    outputs,reuse = {},[]
    for name,c in cohorts.items():
        rows = [dict(row,models={}) for row in c['meta']]
        if name!='new_native':
            previous = base['cohorts'][name]['rows']
            assert [{k:v for k,v in x.items() if k!='models'} for x in previous]==c['meta']
            rows = copy.deepcopy(previous)
            for arm in ['B','C']:
                saved, = [x for x in base['inference'] if x['arm']==arm and x['cohort']==name]
                path = r.ROOT/saved['path']
                verify(path,saved['sha256'])
                values = calibration.load_npz(path)
                assert np.array_equal(values['id'],[x['id'] for x in rows])
                assert np.array_equal(values['y'],[x['y'] for x in rows])
                assert np.array_equal(values['logits'].argmax(1),[x['models'][arm]['argmax_index'] for x in rows])
                reuse.append(dict(cohort=name,arm=arm,logits_path=saved['path'],logits_sha256=saved['sha256'],
                    metadata_order_exact=True,argmax_exact=True,reused_readout_arms=[arm,arm+'_cal'],new_neural_forward=False))
        else:
            for arm in ['B','C']:
                z = forward(arm,name,c['X'],c['batch'],[x['id'] for x in rows],[x['y'] for x in rows])
                calibration.score_rows(rows,arm,z,old['temperature'],old['accept_threshold'],classes)
                cal = calibrations[arm+'_cal']
                calibration.score_rows(rows,arm+'_cal',z,cal['temperature'],cal['accept_threshold'],classes)
        z = forward('D',name,c['X'],c['batch'],[x['id'] for x in rows],[x['y'] for x in rows])
        calibration.score_rows(rows,'D',z,old['temperature'],old['accept_threshold'],classes)
        calibration.score_rows(rows,'D_cal',z,temperature,gate,classes)
        outputs[name] = dict(rows=rows)
        summarize(name,outputs[name])
        if name!='new_native':
            for group,previous in base['cohorts'][name]['summaries'].items():
                assert {arm:outputs[name]['summaries'][group][arm] for arm in previous}==previous
        print(json.dumps(dict(cohort=name,summaries={k:v for k,v in outputs[name]['summaries'].items() if k in ['all','split=train','split=development']})),flush=True)
    decisions = {}
    for label,b,c,d in [('primary','B','C','D'),('secondary','B_cal','C_cal','D_cal')]:
        project = restricted.advance_decision(outputs,plan['project_criterion'],b,d)
        added = added_guard(outputs,plan['added_OE_value_guard'],b,c,d)
        decisions[label] = dict(project_guard=project,added_OE_value_guard=added,
            passed=project['passed'] and added['passed'],can_justify_seed_confirmation=label=='primary' and project['passed'] and added['passed'])
    for key,decision in base['decisions'].items():
        assert not decision['passed']
    for arm,model in models.items():
        assert calibration.parameter_digest(model)==digests[arm]
    assert r.sha256(output/'frozen_calibration.json')==frozen_digest
    for rel,digest in sources.items():
        assert r.sha256(r.ROOT/rel)==digest, f'Changed source after evaluation: {rel}'
    result = dict(status='native_OE_development_evaluation_complete',completed_utc=now(),
        new_neural_fits=1,new_scalar_temperature_fits=1,model_seed=42,test_readout_performed=False,policy_adopted=False,
        original_failures_preserved=True,original_failed_decisions=base['decisions'],
        primary_operating_point=old,calibrations=calibrations,class_order=classes,
        plan_sha256=r.sha256(plan_path),training_summary_sha256=r.sha256(folder/'summary.json'),
        base_readout_sha256=r.sha256(paths['base_readout']),frozen_calibration_sha256=frozen_digest,
        baseline_reuse=reuse,inference=inference,model_state_sha256=digests,
        all_model_weights_and_buffers_unchanged_during_evaluation=True,sources_unchanged_at_end=True,
        cohorts=outputs,decisions=decisions,primary_passed=decisions['primary']['passed'],
        secondary_cannot_rescue_primary_failure=True,limitations=base['limitations']+design['scope_limits']+ready['limitations'],
        sources_sha256=sources,total_seconds=time.perf_counter()-started)
    write(HERE/'readout.json',result)
    write(HERE/'decision.json',dict(status='native_OE_development_decision_complete',completed_utc=now(),
        decisions=decisions,primary_passed=decisions['primary']['passed'],secondary_cannot_rescue_primary_failure=True,
        original_failures_preserved=True,policy_adopted=False,test_readout_performed=False,seed_confirmation_started=False,
        readout_sha256=r.sha256(HERE/'readout.json')))
    print(json.dumps(dict(status=result['status'],decisions=decisions,total_seconds=result['total_seconds'])),flush=True)


if __name__=='__main__':
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    with torch.inference_mode(),torch.backends.nnpack.flags(enabled=False):
        main()
