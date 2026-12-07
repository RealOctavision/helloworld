"""Evaluate known-only source-preservation F; preserve all prior D failures and frozen gates."""
from datetime import datetime, timezone
from pathlib import Path
import copy
import json
import sys
import time
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent/'2026-10-04_native_oe_confirmation'))
import evaluate_confirmation as confirmation
import teacher_lab

r, calibration, prior, restricted = confirmation.r, confirmation.calibration, confirmation.prior, confirmation.restricted
write, relative = calibration.write, calibration.relative
ARMS = ['B','C','D','E','F']
CONTRASTS = [('B','C'),('C','D'),('B','D'),('B','E'),('D','E'),('B','F'),('C','F'),('D','F'),('E','F')]


def source_guard(outputs, after):
    """Original B-relative source checks, without native or local-OE criteria."""
    changes = {}
    for name in ['202505','QUIC22_Week47']:
        a,b = [outputs[name]['summaries']['all'][arm] for arm in ['B',after]]
        changes[name] = dict(correct_accept_delta=b['correct_accepts']-a['correct_accepts'],
            unknown_accept_delta=b['unknown_accepts']-a['unknown_accepts'])
    checks = dict(unknown_no_increase=all(x['unknown_accept_delta']<=0 for x in changes.values()),
        correct_accept_loss_at_most_two=all(x['correct_accept_delta']>=-2 for x in changes.values()))
    return dict(before='B',after=after,changes=changes,checks=checks,passed=all(checks.values()))


def preservation_guard(outputs, criterion, before='D', source_known_loss_limit=0):
    native, source, unknown = {}, {}, {}
    for name in criterion['native_known_groups']:
        a,b = [outputs[name]['summaries']['split=development'][arm] for arm in [before,'F']]
        native[name] = dict(known=a['known'],before=a,after=b,
            correct_accept_delta=b['correct_accepts']-a['correct_accepts'],
            argmax_delta=b['argmax_correct']-a['argmax_correct'])
    for name in criterion['source_groups']:
        a,b = [outputs[name]['summaries']['all'][arm] for arm in [before,'F']]
        source[name] = dict(before=a,after=b,correct_accept_delta=b['correct_accepts']-a['correct_accepts'],
            unknown_accept_delta=b['unknown_accepts']-a['unknown_accepts'])
    old = [x for x in outputs['native']['rows'] if x['split']=='development' and x['y']<0]
    new = [x for x in outputs['new_native']['rows'] if x['split']=='development' and x['y']<0]
    groups = dict(old_native=old,new_OE_services=[x for x in new if x['service']!='bing'],
        new_Bing=[x for x in new if x['service']=='bing'])
    assert [len(xs) for xs in groups.values()]==[6,6,2]
    for name,rows in groups.items():
        a,b = [prior.count(rows,arm)['unknown_accepts'] for arm in [before,'F']]
        unknown[name] = dict(n=len(rows),before=a,after=b,delta=b-a)
    checks = dict(native_correct_accept_loss_at_most_one=all(x['correct_accept_delta']>=-criterion['native_correct_accept_loss_at_most'] for x in native.values()),
        native_argmax_loss_at_most_one=all(x['argmax_delta']>=-criterion['native_argmax_loss_at_most'] for x in native.values()),
        source_correct_accept_within_registered_loss_limit=all(x['correct_accept_delta']>=-source_known_loss_limit for x in source.values()),
        source_unknown_accept_no_increase=all(x['unknown_accept_delta']<=0 for x in source.values()),
        local_unknown_accept_no_increase=all(x['delta']<=0 for x in unknown.values()))
    return dict(before=before,after='F',criterion=criterion,source_known_loss_limit=source_known_loss_limit,native_groups=native,source_groups=source,
        local_unknown_groups=unknown,checks=checks,passed=all(checks.values()))


def summarize(name, rows):
    groups = {'all':rows}
    for key in ['split','service','role','workload']:
        for value in sorted({x[key] for x in rows}):
            groups[key+'='+value] = [x for x in rows if x[key]==value]
    sessions = {}
    if name in ['native','new_native']:
        for split in ['train','development']:
            for service in sorted({x['service'] for x in rows}):
                groups[split+'/'+service] = [x for x in rows if x['split']==split and x['service']==service]
        for sid in sorted({x['capture_id'] for x in rows}):
            chosen = [x for x in rows if x['capture_id']==sid]
            sessions[sid] = dict(split=chosen[0]['split'],service=chosen[0]['service'],n=len(chosen),
                counts={arm:prior.count(chosen,arm) for arm in ARMS})
    return dict(rows=rows,session_groups=sessions,
        summaries={group:{arm:prior.count(xs,arm) for arm in ARMS} for group,xs in groups.items()},
        paired={group:{a+'_to_'+b:prior.paired(xs,a,b) for a,b in CONTRASTS} for group,xs in groups.items()})


def main():
    started = time.perf_counter()
    plan_path = HERE/'plan.json'
    plan = r.READ(plan_path)
    assert plan['status']=='registered_before_training' and plan['seeds']==[42,43,44] and plan['steps']==100
    paths = {key:ROOT/value for key,value in plan['paths'].items()}
    sources = dict(plan['sources_sha256'])

    def verify(path, expected=None):
        digest = r.sha256(path)
        if expected is not None: assert digest==expected,path
        key = relative(path)
        if key in sources: assert sources[key]==digest,path
        sources[key] = digest
        return digest

    for path,digest in list(sources.items()): verify(ROOT/path,digest)
    assert all(relative(path) in sources for path in paths.values())
    assert paths['evaluator'].resolve()==Path(__file__).resolve()
    baseline = r.READ(paths['baseline_readout'])
    assert baseline['status']=='source_consistency_development_evaluation_complete' and not baseline['candidate_freeze_eligible']
    design, protocol, ready = [r.READ(paths[key]) for key in ['design','protocol','readiness']]
    assert design['changed_variable']['temperature']==plan['consistency']['temperature']==2.0
    assert design['changed_variable']['coefficient']==plan['consistency']['coefficient']==0.5
    assert not any(ready['train_development_collisions'].values())
    assert not any(ready['contradictory_training_inputs'].values())
    classes = protocol['class_order'];r.runner.legacy.CLASSES = classes
    folder = HERE/plan['output_dir']
    summary = r.READ(folder/'summary.json')
    verify(folder/'summary.json')
    assert summary['status']=='complete' and set(summary['seeds'])=={'42','43','44'}
    assert summary['plan_sha256']==r.sha256(plan_path)
    assert summary['trainer_sha256']==r.sha256(paths['trainer'])
    output = folder/'evaluation';output.mkdir(exist_ok=False)
    cohorts = {}
    for name,prefix,n in [('native','old',33),('new_native','new',29)]:
        manifest = r.READ(paths[prefix+'_manifest']);inputs = calibration.load_npz(paths[prefix+'_inputs'])
        assert manifest['class_order']==classes
        verify(paths[prefix+'_inputs'],manifest['inputs_sha256'])
        assert inputs['X'].shape==(n,3,30) and inputs['X'].dtype==np.int32
        assert np.array_equal(inputs['y'],[x['y'] for x in manifest['rows']])
        cohorts[name] = dict(X=inputs['X'],rows=manifest['rows'],batch=1)
    for name in ['202505','QUIC22_Week47']:
        path = ROOT/f'experiments/2026-10-01_autoloop/current_runtime_results/deadline_temporal_gate_cpu_cost/{name}_half_pool.npz'
        assert relative(path) in sources
        pool = calibration.load_npz(path)
        assert len(pool['y'])==512 and (pool['y']<0).sum()==256
        rows = [dict(id=f'{name}/{str(i)}',y=int(y),service=classes[y] if y>=0 else 'cached_unknown',
            role='cached_connection',split='source_reference',workload='source_reference') for i,y in zip(pool['id'],pool['y'])]
        cohorts[name] = dict(X=r.cropped(pool['X'],500),rows=rows,batch=64)
    results, inference = {}, []
    for seed in plan['seeds']:
        key = str(seed);entry = plan['per_seed'][key];previous = baseline['seeds'][key]
        seed_dir = folder/f'seed{seed}';saved = summary['seeds'][key]
        assert saved==r.READ(seed_dir/'summary.json') and saved['status']=='complete' and set(saved['arms'])=={'F'}
        verify(seed_dir/'summary.json')
        metric = saved['arms']['F'];identity = metric['identity']
        assert metric==r.READ(seed_dir/'metrics.json')
        verify(seed_dir/'metrics.json')
        assert metric['status']=='complete' and metric['steps']==100 and metric['trainable_parameters']==897641
        assert metric['bn_buffers_unchanged'] and metric['finite_state']
        assert metric['paired_known_rng_exact'] and metric['first_step_known_loss_exact']
        assert metric['training_target_forward_batches']==0 and metric['training_target_forward_rows']==0
        assert metric['consistency']['coefficient']==.5 and metric['consistency']['source_outside_rows']==0
        assert identity['plan_sha256']==r.sha256(plan_path) and identity['trainer_sha256']==r.sha256(paths['trainer'])
        for filename,field in [('source_targets.npz','source_targets_sha256'),('training_register.json','training_register_sha256')]:
            verify(seed_dir/filename,identity[field])
        verify(ROOT/entry['cached_targets_path'],entry['cached_targets_sha256'])
        assert identity['source_targets_sha256']==entry['cached_targets_sha256']
        for field,pathkey in [('schedule_sha256','base_schedule'),('native_oe_schedule_sha256','native_oe_schedule')]:
            verify(ROOT/entry[pathkey],identity[field])
        controls = {arm:r.READ(ROOT/entry['control_'+arm+'_metrics']) for arm in ['B','D']}
        for arm,control in controls.items():
            assert identity['control_'+arm+'_checkpoint_sha256']==control['checkpoint_sha256']
            verify(ROOT/control['checkpoint_path'],control['checkpoint_sha256'])
            assert metric['initial_state_sha256']==control['initial_state_sha256']
        policy = protocol['seeds'][key]['calibration']
        assert policy==entry['operating_point']==previous['operating_point']
        checkpoint = ROOT/metric['checkpoint_path']
        assert checkpoint.resolve()==(seed_dir/'last.pt').resolve()
        verify(checkpoint,metric['checkpoint_sha256']);verify(seed_dir/'history.json',metric['history_sha256'])
        model = teacher_lab.make_model(metric['config'])
        model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True),strict=True)
        model.eval().requires_grad_(False)
        assert not any(module.training for module in model.modules())
        before = calibration.parameter_digest(model)
        outputs = {}
        for name,c in cohorts.items():
            rows = copy.deepcopy(previous['cohorts'][name]['rows'])
            assert c['rows']==[{k:v for k,v in row.items() if k!='models'} for row in rows]
            x = torch.from_numpy(r.runner.clip(c['X']))
            logits = torch.cat([model(x[i:i+c['batch']]) for i in range(0,len(x),c['batch'])])
            assert logits.shape==(len(x),20) and logits.dtype==torch.float32 and torch.isfinite(logits).all()
            logpath = output/f'seed{seed}_F_{name}_logits.npz'
            np.savez_compressed(logpath,id=np.asarray([x['id'] for x in rows]),y=np.asarray([x['y'] for x in rows]),logits=logits.numpy())
            inference.append(dict(seed=seed,arm='F',cohort=name,n=len(rows),batch=c['batch'],path=relative(logpath),sha256=r.sha256(logpath)))
            calibration.score_rows(rows,'F',logits,policy['temperature'],policy['accept_threshold'],classes)
            outputs[name] = summarize(name,rows)
            for group,counts in outputs[name]['summaries'].items():
                assert {arm:counts[arm] for arm in ['B','C','D','E']}=={arm:previous['cohorts'][name]['summaries'][group][arm] for arm in ['B','C','D','E']}
        assert calibration.parameter_digest(model)==before
        project = restricted.advance_decision(outputs,plan['project_criterion'],'B','F')
        preserve = preservation_guard(outputs,plan['source_preservation_criterion'])
        component = preservation_guard(outputs,plan['source_preservation_criterion'],before='E',
            source_known_loss_limit=plan['component_value_criterion']['source_known_correct_accept_loss_at_most'])
        component['criterion'] = plan['component_value_criterion']
        old_source, new_source = source_guard(outputs,'D'), source_guard(outputs,'F')
        decision = dict(project_guard=project,preservation_guard=preserve,component_guard=component,original_D_source_guard=old_source,
            F_source_guard=new_source,failed_source_guard_recovered=not old_source['passed'] and new_source['passed'])
        results[key] = dict(cohorts=outputs,decision=decision,operating_point=policy,model_state_sha256=before)
        print(json.dumps(dict(seed=seed,decision=decision)),flush=True)
    recovered = [seed for seed in ['43','44'] if results[seed]['decision']['failed_source_guard_recovered']]
    preserved = all(x['decision']['preservation_guard']['passed'] for x in results.values())
    diagnostic = preserved and bool(recovered)
    all_project = all(x['decision']['project_guard']['passed'] for x in results.values())
    strict_component_cells = [dict(seed=seed,cohort=name,delta=value['unknown_accept_delta'])
        for seed,run in results.items() for name,value in run['decision']['component_guard']['source_groups'].items()
        if value['unknown_accept_delta']<0]
    component_value = all(x['decision']['component_guard']['passed'] for x in results.values()) and bool(strict_component_cells)
    eligible = diagnostic and all_project and component_value
    for path,digest in sources.items(): assert r.sha256(ROOT/path)==digest,path
    result = dict(status='known_consistency_development_evaluation_complete',completed_utc=datetime.now(timezone.utc).isoformat(),
        seeds=results,all_seeds_preservation_passed=preserved,recovered_failed_source_seeds=recovered,
        diagnostic_progress=diagnostic,all_original_project_guards_passed=all_project,candidate_freeze_eligible=eligible,
        component_value_passed=component_value,strict_component_improvement_cells=strict_component_cells,
        aggregate_criterion=plan['aggregate_criterion'],original_D_confirmation_passed=False,
        original_D_failures_preserved=True,original_D_decisions=baseline['original_D_decisions'],
        original_E_failures_preserved=True,original_E_decisions={key:run['decision'] for key,run in baseline['seeds'].items()},
        new_neural_fits=3,new_calibrations=0,new_development_forward_calls=12,new_independent_development_rows=0,
        test_readout_performed=False,policy_adopted=False,candidate_frozen=False,baseline_neural_forward_repeated=False,
        plan_sha256=r.sha256(plan_path),baseline_readout_sha256=r.sha256(paths['baseline_readout']),
        inference=inference,sources_sha256=sources,sources_unchanged_at_end=True,
        weights_and_buffers_unchanged_during_evaluation=True,limitations=plan['limitations'],total_seconds=time.perf_counter()-started)
    write(HERE/'readout.json',result)
    write(HERE/'decision.json',dict(status='known_consistency_decision_complete',completed_utc=result['completed_utc'],
        per_seed={key:x['decision'] for key,x in results.items()},all_seeds_preservation_passed=preserved,
        recovered_failed_source_seeds=recovered,diagnostic_progress=diagnostic,
        all_original_project_guards_passed=all_project,candidate_freeze_eligible=eligible,
        component_value_passed=component_value,strict_component_improvement_cells=strict_component_cells,
        original_D_failures_preserved=True,candidate_frozen=False,policy_adopted=False,test_readout_performed=False,
        readout_sha256=r.sha256(HERE/'readout.json')))
    print(json.dumps(dict(status=result['status'],diagnostic_progress=diagnostic,candidate_freeze_eligible=eligible,total_seconds=result['total_seconds'])),flush=True)


if __name__=='__main__':
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    with torch.inference_mode(),torch.backends.nnpack.flags(enabled=False):main()
