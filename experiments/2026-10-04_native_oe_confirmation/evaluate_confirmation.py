"""Read both completed paired seed repetitions using original per-seed gates."""
from pathlib import Path
from datetime import datetime, timezone
import json
import sys
import time
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent/'2026-10-03_native_outside'))
import evaluate_native_oe as previous
import teacher_lab

r, calibration, prior, restricted = previous.r, previous.calibration, previous.prior, previous.restricted
write = calibration.write
relative = calibration.relative
ARMS = ['B', 'C', 'D']
CONTRASTS = [('B','C'), ('B','D'), ('C','D')]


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
            selected = [x for x in rows if x['capture_id']==sid]
            sessions[sid] = dict(split=selected[0]['split'],service=selected[0]['service'],n=len(selected),
                counts={arm:prior.count(selected,arm) for arm in ARMS})
    return dict(rows=rows,session_groups=sessions,
        summaries={group:{arm:prior.count(xs,arm) for arm in ARMS} for group,xs in groups.items()},
        paired={group:{a+'_to_'+b:prior.paired(xs,a,b) for a,b in CONTRASTS} for group,xs in groups.items()})


def main():
    started = time.perf_counter()
    plan_path = HERE/'plan.json'
    plan = r.READ(plan_path)
    assert plan['status']=='registered_before_training' and plan['seeds']==[43,44] and plan['steps']==100
    paths = {key:ROOT/value for key,value in plan['paths'].items()}
    sources = dict(plan['sources_sha256'])

    def verify(path, expected=None):
        digest = r.sha256(path)
        if expected is not None: assert digest==expected, path
        key = relative(path)
        if key in sources: assert sources[key]==digest, path
        sources[key] = digest
        return digest

    for path,digest in list(sources.items()): verify(ROOT/path,digest)
    assert paths['evaluator'].resolve()==Path(__file__).resolve()
    assert all(relative(path) in sources for path in paths.values())
    protocol = r.READ(paths['protocol'])
    classes = protocol['class_order']
    r.runner.legacy.CLASSES = classes
    pilot = r.READ(paths['pilot_readout'])
    assert pilot['status']=='native_OE_development_evaluation_complete' and pilot['primary_passed']
    assert plan['project_criterion']==pilot['decisions']['primary']['project_guard']['original_criteria']
    assert plan['added_OE_value_guard']==pilot['decisions']['primary']['added_OE_value_guard']['criteria']
    assert plan['confirmation_criterion']['rule']=='every_seed_passes_both_primary_guards'
    ready = r.READ(paths['readiness'])
    assert not any(ready['train_development_collisions'].values())
    assert not any(ready['contradictory_training_inputs'].values())
    folder = HERE/plan['output_dir']
    summary = r.READ(folder/'summary.json')
    verify(folder/'summary.json')
    assert summary['status']=='complete' and set(summary['seeds'])=={'43','44'}
    assert summary['plan_sha256']==r.sha256(plan_path)
    assert summary['trainer_sha256']==r.sha256(paths['trainer'])
    output = folder/'evaluation'
    output.mkdir(exist_ok=False)
    cohorts = {}
    for name,prefix,n in [('native','old',33),('new_native','new',29)]:
        manifest = r.READ(paths[prefix+'_manifest'])
        inputs = calibration.load_npz(paths[prefix+'_inputs'])
        assert manifest['class_order']==classes
        verify(paths[prefix+'_inputs'],manifest['inputs_sha256'])
        assert inputs['X'].shape==(n,3,30) and inputs['X'].dtype==np.int32
        assert np.array_equal(inputs['y'],[row['y'] for row in manifest['rows']])
        cohorts[name] = dict(X=inputs['X'],rows=manifest['rows'],batch=1)
    for name in ['202505','QUIC22_Week47']:
        path = ROOT/f'experiments/2026-10-01_autoloop/current_runtime_results/deadline_temporal_gate_cpu_cost/{name}_half_pool.npz'
        assert relative(path) in sources
        pool = calibration.load_npz(path)
        assert len(pool['y'])==512 and (pool['y']<0).sum()==256
        rows = [dict(id=f'{name}/{str(i)}',y=int(y),service=classes[y] if y>=0 else 'cached_unknown',
            role='cached_connection',split='source_reference',workload='source_reference') for i,y in zip(pool['id'],pool['y'])]
        cohorts[name] = dict(X=r.cropped(pool['X'],500),rows=rows,batch=64)
    for name,cohort in cohorts.items():
        assert cohort['rows']==[{k:v for k,v in row.items() if k!='models'} for row in pilot['cohorts'][name]['rows']]
    results = {'42':dict(reused=True,new_forwards=0,cohorts=pilot['cohorts'],decision=pilot['decisions']['primary'],
        operating_point=pilot['primary_operating_point'],source_readout=relative(paths['pilot_readout']),
        source_sha256=r.sha256(paths['pilot_readout']))}
    inference = []
    for seed in plan['seeds']:
        seed_dir = folder/f'seed{seed}'
        saved = summary['seeds'][str(seed)]
        assert saved==r.READ(seed_dir/'summary.json')
        assert saved['status']=='complete' and set(saved['arms'])==set(ARMS)
        assert all(saved[key] for key in ['paired_known_dropout_rng_exact','first_C_D_known_loss_exact',
            'source_oe_B_C_identical','source_oe_first48_C_D_identical','native_oe_dropout_shape_and_rng_identical'])
        verify(seed_dir/'summary.json')
        for filename,key in [('training_register.json','training_register_sha256'),
                             ('schedule.npz','schedule_sha256'),('native_oe_schedule.npz','native_oe_schedule_sha256')]:
            verify(seed_dir/filename,saved['identity'][key])
        register = r.READ(seed_dir/'training_register.json')
        policy = protocol['seeds'][str(seed)]['calibration']
        assert policy==plan['per_seed'][str(seed)]['operating_point']
        outputs = {name:dict(rows=[dict(row,models={}) for row in c['rows']]) for name,c in cohorts.items()}
        for arm in ARMS:
            metric = saved['arms'][arm]
            assert metric==r.READ(seed_dir/arm/'metrics.json')
            verify(seed_dir/arm/'metrics.json')
            assert metric['status']=='complete' and metric['steps']==100 and metric['trainable_parameters']==897641
            assert metric['bn_buffers_unchanged'] and metric['finite_state']
            assert metric['identity']==saved['identity']
            assert metric['initial_state_sha256']==register['initial_state_sha256']
            assert metric['identity']['plan_sha256']==r.sha256(plan_path)
            assert metric['identity']['trainer_sha256']==r.sha256(paths['trainer'])
            checkpoint = ROOT/metric['checkpoint_path']
            assert checkpoint.resolve()==(seed_dir/arm/'last.pt').resolve()
            verify(checkpoint,metric['checkpoint_sha256'])
            verify(seed_dir/arm/'history.json',metric['history_sha256'])
            # Use the same model factory as paired training, with its recorded config.
            model = teacher_lab.make_model(metric['config'])
            model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True),strict=True)
            model.eval().requires_grad_(False)
            assert not any(module.training for module in model.modules())
            before = calibration.parameter_digest(model)
            for name,c in cohorts.items():
                x = torch.from_numpy(r.runner.clip(c['X']))
                logits = torch.cat([model(x[i:i+c['batch']]) for i in range(0,len(x),c['batch'])])
                assert logits.shape==(len(x),20) and logits.dtype==torch.float32 and torch.isfinite(logits).all()
                rows = outputs[name]['rows']
                logpath = output/f'seed{seed}_{arm}_{name}_logits.npz'
                np.savez_compressed(logpath,id=np.asarray([x['id'] for x in rows]),y=np.asarray([x['y'] for x in rows]),logits=logits.numpy())
                inference.append(dict(seed=seed,arm=arm,cohort=name,n=len(rows),batch=c['batch'],path=relative(logpath),sha256=r.sha256(logpath)))
                calibration.score_rows(rows,arm,logits,policy['temperature'],policy['accept_threshold'],classes)
            assert calibration.parameter_digest(model)==before
        outputs = {name:summarize(name,c['rows']) for name,c in outputs.items()}
        project = restricted.advance_decision(outputs,plan['project_criterion'],'B','D')
        added = previous.added_guard(outputs,plan['added_OE_value_guard'],'B','C','D')
        decision = dict(project_guard=project,added_OE_value_guard=added,passed=project['passed'] and added['passed'])
        results[str(seed)] = dict(reused=False,new_forwards=12,cohorts=outputs,decision=decision,operating_point=policy)
        print(json.dumps(dict(seed=seed,decision=decision)),flush=True)
    passed = all(result['decision']['passed'] for result in results.values())
    for path,digest in sources.items(): assert r.sha256(ROOT/path)==digest, path
    readout = dict(status='native_OE_seed_confirmation_complete',completed_utc=datetime.now(timezone.utc).isoformat(),
        seeds=results,all_three_seeds_passed=passed,confirmation_criterion=plan['confirmation_criterion'],
        new_neural_fits=6,new_calibrations=0,new_neural_forwards=24,test_readout_performed=False,policy_adopted=False,
        new_independent_development_rows=0,plan_sha256=r.sha256(plan_path),inference=inference,
        sources_sha256=sources,sources_unchanged_at_end=True,weights_and_buffers_unchanged_during_evaluation=True,
        limitations=plan['limitations'],total_seconds=time.perf_counter()-started)
    write(HERE/'readout.json',readout)
    write(HERE/'decision.json',dict(status='seed_confirmation_decision_complete',completed_utc=readout['completed_utc'],
        all_three_seeds_passed=passed,per_seed={seed:result['decision'] for seed,result in results.items()},
        candidate_frozen=False,test_collected_or_read=False,policy_adopted=False,
        next_action='Freeze candidate and register a new independent test' if passed else 'Keep failed seeds; diagnose before changing one training variable',
        readout_sha256=r.sha256(HERE/'readout.json')))
    print(json.dumps(dict(status=readout['status'],all_three_seeds_passed=passed,total_seconds=readout['total_seconds'])),flush=True)


if __name__=='__main__':
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    with torch.inference_mode(),torch.backends.nnpack.flags(enabled=False):main()
