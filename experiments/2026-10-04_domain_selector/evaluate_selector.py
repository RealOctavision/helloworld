"""Frozen AD domain gate on existing observed inputs; cache B/U, extract A once."""
from datetime import datetime, timezone
from pathlib import Path
import argparse
import copy
import importlib.util
import json
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
SOURCE=HERE.parent/'2026-10-04_client_profile_shift/evaluate_frozen_candidates.py'
spec=importlib.util.spec_from_file_location('AD_immutable_AC_evaluator',SOURCE)
AC=importlib.util.module_from_spec(spec);spec.loader.exec_module(AC)
r,calibration,prior,head=AC.r,AC.calibration,AC.prior,AC.head
write,relative,array_sha=AC.write,AC.relative,AC.array_sha
SEEDS=[42,43,44]
REFS=['202505','QUIC22_Week47']
NATIVE=['native','new_native','fresh_native','O_cloud','R_known','AB_fresh','AC_profile']
EXPECTED=dict(native=15,new_native=17,fresh_native=48,**{'202505':512,'QUIC22_Week47':512},O_cloud=46,R_known=24,AB_fresh=45,AC_profile=21)
RUNTIME=dict(device='cpu',dtype='float32',gate_dtype='float64',threads=1,interop_threads=1,
    deterministic=True,nnpack=False,native_batch=1,reference_batch=64)
COST=dict(cohort='AC_profile',seeds=SEEDS,methods=['B','U','selector'],warmup_passes=3,timed_passes=10,
    batch=1,method_order='cyclic_rotate_by_pass',logits_atol=1e-5,gate_logit_atol=1e-8,
    scope='Raw500 clip + tensor + A encoder + FP64 standardization/gate + selected U head or separate full B + original entropy policy; standalone B/U use same preprocessing/scoring. No packet wait or file/model loading inside timing.',
    requests_per_method=819,total_requests=2457,timed_requests=1890,
    accounting='Warmups and timing separated; actual A/B encoder passes and B fallback counts recorded separately from development readout.')


def configure_runtime():
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.nnpack.set_flags(False)


def prepare_plan():
    design_path=HERE/'design.json'
    design=r.READ(design_path if design_path.exists() else HERE/'design.draft.json')
    paths=dict(design=relative(design_path),readiness=relative(HERE/'readiness.json'),
        evaluator=relative(Path(__file__)),benchmark=relative(HERE/'benchmark_selector.py'),
        fitter=relative(HERE/'fit_gate.py'),fit_plan=relative(HERE/'training_plan.json'),fit_summary=relative(HERE/'runs/summary.json'),
        protocol='experiments/2026-10-03_input_contract/frozen_protocol.json',
        U_readout='experiments/2026-10-04_matched_instagram_support/readout.json',
        U_plan='experiments/2026-10-04_matched_instagram_support/evaluation_plan.json',
        AB_readout='experiments/2026-10-04_fresh_session_replication/readout.json',
        AB_admission='experiments/2026-10-04_fresh_session_replication/admission.json',
        AC_readout='experiments/2026-10-04_client_profile_shift/readout.json',
        AC_admission='experiments/2026-10-04_client_profile_shift/admission.json')
    files=set(paths.values());pending=[];cohorts={};ready=None
    if (HERE/'readiness.json').exists():
        ready=r.READ(HERE/'readiness.json')
        cohorts=copy.deepcopy(ready['development_inputs_by_cohort'])
        assert set(cohorts)==set(EXPECTED)
        for name,e in cohorts.items():
            assert e['n']==EXPECTED[name] and e['batch']==(64 if name in REFS else 1)
            files.add(e['input_path'])
        overlap=design['split_and_source_integrity'].get('actual_input_overlap',{})
        if not ready.get('training_ready') or (not ready.get('development_ready') and not overlap.get('no_rows_removed')):
            pending.append('readiness requires explicit resolution before evaluation')
    baselines={name:r.READ(ROOT/paths[name+'_readout']) for name in ['U','AB','AC']}
    per_seed={}
    for seed in SEEDS:
        key=str(seed);sd=design['training_data']['per_seed'][key]
        per_seed[key]=dict(gate=relative(HERE/f'runs/seed{seed}/gate.pt'),result=relative(HERE/f'runs/seed{seed}/result.json'),
            B_config=str(Path(sd['fixed_experts']['B']['checkpoint_path']).parent/'metrics.json'))
        files.update(per_seed[key].values())
        files.update([sd['original_A_checkpoint']['checkpoint_path'],sd['original_A_checkpoint']['config_source'],
            sd['fixed_experts']['B']['checkpoint_path'],sd['fixed_experts']['U']['terminal_head_path'],
            sd['fixed_experts']['U']['feature_receipt_path'],sd['fixed_experts']['U']['result_path']])
        for name,entry in cohorts.items():
            readout=baselines['AB' if name=='AB_fresh' else 'AC' if name=='AC_profile' else 'U']
            records=[v for v in readout['inference'] if v['seed']==seed and v['arm']=='U' and (name in ['AB_fresh','AC_profile'] or v['cohort']==name)]
            assert len(records)==1
            entry.setdefault('U_cache_records',{})[key]=copy.deepcopy(records[0]);files.add(records[0]['path'])
    for module in list(sys.modules.values()):
        filename=getattr(module,'__file__',None)
        if filename:
            path=Path(filename).resolve()
            if path.is_file() and path.suffix=='.py' and path.is_relative_to(ROOT) and '.venv' not in path.parts:files.add(relative(path))
    sources={}
    for path in sorted(files):
        if (ROOT/path).is_file():sources[path]=r.sha256(ROOT/path)
        else:pending.append(path)
    if (HERE/'runs/summary.json').exists():
        summary=r.READ(HERE/'runs/summary.json')
        if summary.get('status')!='all_three_TRAIN_gates_terminal':pending.append('all three terminal TRAIN gates required')
    plan=dict(status='draft_pending_inputs_or_all_TRAIN_gates' if pending else 'draft_ready_for_evaluation_registration',
        created_utc=datetime.now(timezone.utc).isoformat(),stage='AD_TRAIN_only_B_U_domain_selector_diagnostic',seeds=SEEDS,
        paths=paths,per_seed=per_seed,cohorts=cohorts,sources_sha256=sources,pending_paths=pending,runtime=RUNTIME,cost=COST,
        output_dir='runs/evaluation',design_basis_sha256=r.sha256(design_path if design_path.exists() else HERE/'design.draft.json'),
        planned_A_feature_rows=3720,planned_A_feature_batches=696,planned_AC_B_rows=63,planned_AC_B_batches=63,
        scored_rows_per_seed=1240,scored_rows_total=3720,existing_B_U_encoder_forwards_repeated=0,
        freeze_order='All3 TRAIN gates and standardizers complete/hash-pinned before registration and any evaluation feature extraction; cost recipe frozen here and measured separately after readout.',
        inference_performed_before_registration=False,new_fits=0,new_calibrations=0,new_capture_sessions=0,final_test_opened=False,policy_adopted=False)
    write(HERE/'evaluation_plan.draft.json',plan)
    print(json.dumps(dict(status=plan['status'],pending_paths=pending,evaluator_sha256=r.sha256(Path(__file__)),draft_sha256=r.sha256(HERE/'evaluation_plan.draft.json'))))


def verify_plan(plan):
    assert plan['status']=='registered_before_model_readout' and not plan['pending_paths']
    assert plan['seeds']==SEEDS and plan['runtime']==RUNTIME and plan['cost']==COST
    assert not plan['inference_performed_before_registration']
    for path,digest in plan['sources_sha256'].items():assert r.sha256(ROOT/path)==digest,path
    assert (ROOT/plan['paths']['evaluator']).resolve()==Path(__file__).resolve()
    design=r.READ(ROOT/plan['paths']['design']);ready=r.READ(ROOT/plan['paths']['readiness'])
    assert design['stage']==plan['stage'] and design['status'].startswith('registered_')
    assert r.sha256(ROOT/plan['paths']['design'])==plan['design_basis_sha256']
    assert ready['status']=='TRAIN_cache_and_observed_development_readiness_complete'
    assert ready['training_ready']
    evidence=design['split_and_source_integrity']
    assert evidence['readiness_sha256']==r.sha256(ROOT/plan['paths']['readiness'])
    if not ready['development_ready']:
        assert evidence['actual_input_overlap']==dict(source_ID_overlap=0,capture_session_overlap=0,
            **{'202505_raw500_and_normalized_duplicate_rows_per_seed':58,'QUIC22_Week47_raw500_and_normalized_duplicate_rows_per_seed':1},
            native_seven_cohort_overlap_rows=0,no_rows_removed=True)
        assert 'already observed diagnostics' in evidence['execution_interpretation']
    for seed in SEEDS:
        for name in EXPECTED:
            check=ready['overlap_summary'][str(seed)][name]
            assert check['comparison_complete'] and not check['identity'] and not check['capture_session']
            if name in NATIVE:assert check['disjoint'] and not check['raw500'] and not check['normalized']
            else:assert len(check['raw500'])==len(check['normalized'])==(58 if name=='202505' else 1)
    summary=r.READ(ROOT/plan['paths']['fit_summary'])
    assert summary['status']=='all_three_TRAIN_gates_terminal' and set(summary['seeds'])=={'42','43','44'}
    assert summary['new_gate_fits']==3 and summary['new_encoder_forwards']==0 and summary['development_forward_rows']==0
    assert datetime.fromisoformat(summary['completed_utc'])<=datetime.fromisoformat(plan['registered_utc'])
    for seed in SEEDS:
        result=r.READ(ROOT/plan['per_seed'][str(seed)]['result'])
        assert result['status']=='terminal_gate_recorded' and result['finite_state']
        assert result['gate_sha256']==r.sha256(ROOT/plan['per_seed'][str(seed)]['gate'])
        identity=result['identity']
        assert identity['plan_sha256']==r.sha256(ROOT/plan['paths']['fit_plan'])
        assert identity['fitter_sha256']==r.sha256(ROOT/plan['paths']['fitter'])
        assert identity['design_sha256']==plan['design_basis_sha256']
        assert identity['readiness_sha256']==r.sha256(ROOT/plan['paths']['readiness'])
    return design


def load_inputs(plan):
    paths=plan['paths'];baseline={k:r.READ(ROOT/paths[k+'_readout']) for k in ['U','AB','AC']}
    old_plan=r.READ(ROOT/paths['U_plan']);ready=r.READ(ROOT/paths['readiness'])
    design=r.READ(ROOT/paths['design']);protocol=r.READ(ROOT/paths['protocol'])
    result={}
    for name,e in plan['cohorts'].items():
        for field in ['input_path','input_sha256','indices','ids','labels','n','raw500_array_sha256','normalized_array_sha256','batch','input_transform']:
            assert e[field]==ready['development_inputs_by_cohort'][name][field]
        if name not in ['AB_fresh','AC_profile']:
            for field in ['input_path','input_sha256','indices','ids','labels','n','raw500_array_sha256','batch']:assert e[field]==old_plan['cohorts'][name][field]
        else:
            admission=r.READ(ROOT/paths['AB_admission' if name=='AB_fresh' else 'AC_admission'])
            assert admission['inputs_sha256']==e['input_sha256'] and [row['id'] for row in admission['rows']]==e['ids']
            assert admission['raw500_array_sha256']==e['raw500_array_sha256'] and admission['normalized_array_sha256']==e['normalized_array_sha256']
        assert r.sha256(ROOT/e['input_path'])==e['input_sha256']
        inputs=calibration.load_npz(ROOT/e['input_path']);indices=e['indices']
        raw=inputs['X'][indices]
        if name in REFS:
            assert e['input_transform']=='crop500';raw=r.cropped(raw,500)
        else:assert e['input_transform']=='already_raw500'
        normalized=r.runner.clip(raw)
        assert raw.dtype==np.int32 and raw.shape==(EXPECTED[name],3,30) and array_sha(raw)==e['raw500_array_sha256']
        assert normalized.dtype==np.float32 and array_sha(normalized)==e['normalized_array_sha256'] and np.isfinite(normalized).all()
        assert np.array_equal(inputs['y'][indices],e['labels'])
        rows_by_seed={};saved=baseline['AB' if name=='AB_fresh' else 'AC' if name=='AC_profile' else 'U']
        for seed in SEEDS:
            key=str(seed);sd=saved['seeds'][key]
            fixed=design['training_data']['per_seed'][key]
            assert sd['operating_point']==fixed['fixed_operating_point']==protocol['seeds'][key]['calibration']
            for expert,pathkey,hashkey in [('B','checkpoint_path','checkpoint_sha256'),('U','terminal_head_path','terminal_head_sha256')]:
                candidate=fixed['fixed_experts'][expert]
                if expert!='B' or name!='AC_profile':assert saved['sources_sha256'][candidate[pathkey]]==candidate[hashkey]
            source_rows=sd['rows'] if name in ['AB_fresh','AC_profile'] else sd['cohorts'][name]['rows']
            assert [row['id'] for row in source_rows]==e['ids'] and [row['y'] for row in source_rows]==e['labels']
            rows=[]
            for row in source_rows:
                assert row['split']==('source_reference' if name in REFS else 'development')
                bkey='B' if name in ['native','new_native','fresh_native']+REFS else 'B_source_continuation'
                models={'U':copy.deepcopy(row['models']['U'])}
                if name!='AC_profile':models['B']=copy.deepcopy(row['models'][bkey])
                rows.append(dict(copy.deepcopy(row),models=models))
            record=e['U_cache_records'][key]
            assert record in saved['inference'] and record['seed']==seed and record['batch']==e['batch']
            assert r.sha256(ROOT/record['path'])==record['sha256']
            cache=calibration.load_npz(ROOT/record['path'])
            assert np.array_equal(cache['id'],e['ids']) and np.array_equal(cache['y'],e['labels'])
            assert str(cache['source_inputs_sha256'])==e['input_sha256'] and str(cache['raw500_array_sha256'])==e['raw500_array_sha256']
            if 'selected_indices' in cache:assert np.array_equal(cache['selected_indices'],indices)
            policy=sd['operating_point'];replay=copy.deepcopy(rows)
            calibration.score_rows(replay,'U_replay',torch.from_numpy(cache['logits']),policy['temperature'],policy['accept_threshold'],saved.get('class_order') or r.READ(ROOT/paths['protocol'])['class_order'])
            assert all(a['models']['U']==b['models']['U_replay'] for a,b in zip(rows,replay))
            for row in rows:
                for m in row['models'].values():assert m['accepted']==(m['prediction_index']>=0)==(m['entropy_score']>=policy['accept_threshold'])
            rows_by_seed[key]=rows
        result[name]=dict(raw=raw,normalized=normalized,rows_by_seed=rows_by_seed)
    assert sum(len(c['raw']) for c in result.values())==1240
    return result


def load_runtime(plan,seed):
    key=str(seed);design=r.READ(ROOT/plan['paths']['design']);sd=design['training_data']['per_seed'][key]
    protocol=r.READ(ROOT/plan['paths']['protocol']);classes=protocol['class_order']
    r.runner.legacy.CLASSES=classes;head.expanded.teacher_lab.legacy.CLASSES=classes
    policy=sd['fixed_operating_point'];assert policy==protocol['seeds'][key]['calibration']
    assert r.sha256(ROOT/sd['original_A_checkpoint']['checkpoint_path'])==sd['original_A_checkpoint']['checkpoint_sha256']
    assert r.sha256(ROOT/sd['fixed_experts']['B']['checkpoint_path'])==sd['fixed_experts']['B']['checkpoint_sha256']
    assert r.sha256(ROOT/sd['fixed_experts']['U']['terminal_head_path'])==sd['fixed_experts']['U']['terminal_head_sha256']
    initial=torch.load(ROOT/sd['original_A_checkpoint']['checkpoint_path'],map_location='cpu',weights_only=True)
    assert head.state_digest(initial)==sd['extractor_state_sha256']
    config_A=copy.deepcopy(sd['fixed_experts']['U']['config'])
    config_B=r.READ(ROOT/plan['per_seed'][key]['B_config'])['config']
    models={};identities={}
    for arm,state,config in [('A',initial,config_A),('B',torch.load(ROOT/sd['fixed_experts']['B']['checkpoint_path'],map_location='cpu',weights_only=True),config_B)]:
        assert config['seed']==seed and config['drop'] is None
        model=head.expanded.teacher_lab.make_model(config);model.load_state_dict(state,strict=True);model.eval().requires_grad_(False)
        assert not any(m.training for m in model.modules()) and all(p.dtype==torch.float32 for p in model.parameters())
        models[arm]=model;identities[arm]=head.state_digest(model.state_dict())
    terminal=torch.load(ROOT/sd['fixed_experts']['U']['terminal_head_path'],map_location='cpu',weights_only=True)
    assert set(terminal)=={'weight','bias'}
    for name,shape in [('weight',(20,448)),('bias',(20,))]:assert terminal[name].dtype==torch.float64 and tuple(terminal[name].shape)==shape and torch.isfinite(terminal[name]).all()
    u_head={name:value.float() for name,value in terminal.items()}
    gate=torch.load(ROOT/plan['per_seed'][key]['gate'],map_location='cpu',weights_only=True)
    result=r.READ(ROOT/plan['per_seed'][key]['result'])
    assert gate['identity']==result['identity'] and gate['seed']==seed and gate['threshold']==.5
    assert gate['feature_extractor_state_sha256']==sd['extractor_state_sha256']
    assert gate['A_checkpoint_sha256']==sd['original_A_checkpoint']['checkpoint_sha256']
    for name,shape in [('weight',(448,)),('bias',()),('mu',(448,)),('std',(448,))]:
        assert gate[name].dtype==torch.float64 and tuple(gate[name].shape)==shape and torch.isfinite(gate[name]).all()
    assert (gate['std']>0).all()
    return dict(**models,U_head=u_head,gate=gate,policy=policy,classes=classes,configs={'A':config_A,'B':config_B},identity=identities)


def gate_values(features,gate):
    logits=((features.double()-gate['mu'])/gate['std'])@gate['weight']+gate['bias']
    assert torch.isfinite(logits).all()
    return logits,logits>=0,torch.sigmoid(logits)


def summarize(rows,policy,expected_native):
    groups=dict(all=rows,known=[r for r in rows if r['y']>=0],outside=[r for r in rows if r['y']<0])
    for field in ['service','mode','client_profile']:
        for value in sorted({row[field] for row in rows if field in row}):groups[field+'='+value]=[row for row in rows if row.get(field)==value]
    for field in ['mode','client_profile']:
        for service,value in sorted({(row['service'],row[field]) for row in rows if field in row}):groups[service+'/'+field+'='+value]=[row for row in rows if row.get(field)==value and row['service']==service]
    result=dict(summaries={},paired={},domain_route={})
    for group,selected in groups.items():
        result['summaries'][group]={arm:AC.count(selected,arm) for arm in ['B','U','AD']}
        result['paired'][group]={arm+'_to_AD':AC.paired(selected,arm,'AD',policy['accept_threshold']) for arm in ['B','U']}
        route=sum(row['route']=='U' for row in selected)
        result['domain_route'][group]=dict(n=len(selected),route_U=route,route_B=len(selected)-route,
            expected_native_domain=expected_native,domain_correct=route if expected_native else len(selected)-route,
            unique_capture_sessions=len({r.get('capture_id',r['id']) for r in selected}))
    return result


def decide(cohorts):
    sources={};native={}
    for name,value in cohorts.items():
        counts=value['summaries']['all'];after=counts['AD']
        if name in REFS:
            before=counts['B'];checks=dict(known_CA_strict_no_loss=after['correct_accepts']>=before['correct_accepts'],
                outside_no_increase=after['unknown_accepts']<=before['unknown_accepts'],
                known_CA_historical_loss_le2=after['correct_accepts']>=before['correct_accepts']-2)
            sources[name]=dict(before=before,after=after,checks=checks,strict_passed=checks['known_CA_strict_no_loss'] and checks['outside_no_increase'],
                historical_passed=checks['known_CA_historical_loss_le2'] and checks['outside_no_increase'])
        else:
            before=counts['U'];checks=dict(raw_no_loss=after['argmax_correct']>=before['argmax_correct'],
                correct_accept_no_loss=after['correct_accepts']>=before['correct_accepts'],wrong_accept_no_increase=after['wrong_accepts']<=before['wrong_accepts'],
                outside_accept_no_increase=after['unknown_accepts']<=before['unknown_accepts'])
            native[name]=dict(before=before,after=after,checks=checks,passed=all(checks.values()),partial=name=='AC_profile')
    source_pass=all(v['strict_passed'] for v in sources.values());old_native_pass=all(v['passed'] for n,v in native.items() if n!='AC_profile')
    return dict(source_B_protection=sources,native_U_retention=native,source_strict_passed=source_pass,
        source_historical_passed=all(v['historical_passed'] for v in sources.values()),existing_native_passed=old_native_pass,
        AC_partial_retention_passed=native['AC_profile']['passed'],all_declared_checks_passed=source_pass and all(v['passed'] for v in native.values()),
        interpretation='Observed development diagnostic; no deployment adoption, independent final-test pass, tuning or best-seed selection.')


def execute():
    started=time.perf_counter();plan_path=HERE/'evaluation_plan.json';plan=r.READ(plan_path);design=verify_plan(plan)
    configure_runtime();inputs=load_inputs(plan)
    output=HERE/plan['output_dir'];output.parent.mkdir(parents=True,exist_ok=True);output.mkdir(exist_ok=False)
    frozen=dict(frozen_utc=datetime.now(timezone.utc).isoformat(),evaluation_plan_sha256=r.sha256(plan_path),
        gate_hashes={str(s):r.sha256(ROOT/plan['per_seed'][str(s)]['gate']) for s in SEEDS},readiness_sha256=r.sha256(ROOT/plan['paths']['readiness']),
        source_sha256=plan['sources_sha256'],before_any_model_load=True)
    write(output/'frozen_evaluation_identity.json',frozen);identity_sha=r.sha256(output/'frozen_evaluation_identity.json')
    results={};inference=[]
    with torch.inference_mode(),torch.backends.nnpack.flags(enabled=False):
        for seed in SEEDS:
            key=str(seed);runtime=load_runtime(plan,seed);A,B=runtime['A'],runtime['B'];gate=runtime['gate'];policy=runtime['policy'];cohorts={}
            captures=[];hook=A.backbone.classifier.register_forward_pre_hook(lambda module,args:captures.append(args[0].detach().clone()))
            try:
                for name,entry in plan['cohorts'].items():
                    data=inputs[name];x=torch.from_numpy(data['normalized']);blocks=[];batches=0;max_error=0.
                    for start in range(0,len(x),entry['batch']):
                        captures.clear();logits=A(x[start:start+entry['batch']]);assert len(captures)==1
                        block=captures[0];assert block.shape==(len(logits),448) and block.dtype==torch.float32 and torch.isfinite(block).all()
                        reconstructed=F.linear(block,A.backbone.classifier.weight,A.backbone.classifier.bias)
                        error=float((reconstructed-logits).abs().max());assert error<=1e-6;max_error=max(max_error,error)
                        blocks.append(block);batches+=1
                    features=torch.cat(blocks);g,route,probability=gate_values(features,gate)
                    rows=copy.deepcopy(data['rows_by_seed'][key])
                    if name=='AC_profile':
                        logits=torch.cat([B(x[i:i+1]) for i in range(len(x))]);assert logits.shape==(21,20) and torch.isfinite(logits).all()
                        calibration.score_rows(rows,'B',logits,policy['temperature'],policy['accept_threshold'],runtime['classes'])
                        path=output/f'seed{seed}_B_AC_profile_logits.npz'
                        np.savez_compressed(path,id=np.asarray(entry['ids']),y=np.asarray(entry['labels']),logits=logits.numpy(),
                            source_inputs_sha256=np.asarray(entry['input_sha256']),raw500_array_sha256=np.asarray(entry['raw500_array_sha256']))
                        inference.append(dict(seed=seed,arm='B',cohort=name,n=21,batch=1,batches=21,path=relative(path),sha256=r.sha256(path),
                            source_inputs_sha256=entry['input_sha256'],raw500_array_sha256=entry['raw500_array_sha256']))
                    for i,row in enumerate(rows):
                        branch='U' if route[i] else 'B';row['models']['AD']=copy.deepcopy(row['models'][branch]);row['route']=branch
                        row['gate_logit']=float(g[i]);row['gate_native_probability']=float(probability[i])
                    path=output/f'seed{seed}_{name}_features.npz'
                    np.savez_compressed(path,id=np.asarray(entry['ids']),y=np.asarray(entry['labels']),features=features.numpy(),
                        gate_logit=g.numpy(),route_U=route.numpy(),source_inputs_sha256=np.asarray(entry['input_sha256']),
                        raw500_array_sha256=np.asarray(entry['raw500_array_sha256']),normalized_array_sha256=np.asarray(entry['normalized_array_sha256']),
                        gate_sha256=np.asarray(r.sha256(ROOT/plan['per_seed'][key]['gate'])),A_state_sha256=np.asarray(runtime['identity']['A']))
                    inference.append(dict(seed=seed,arm='A_features',cohort=name,n=len(rows),batch=entry['batch'],batches=batches,path=relative(path),sha256=r.sha256(path),
                        source_inputs_sha256=entry['input_sha256'],raw500_array_sha256=entry['raw500_array_sha256'],normalized_array_sha256=entry['normalized_array_sha256'],
                        classifier_prehook_feature_shape=[len(rows),448],classifier_reconstruction_max_error=max_error))
                    cohorts[name]=dict(rows=rows,**summarize(rows,policy,name not in REFS))
                    print(json.dumps(dict(seed=seed,cohort=name,n=len(rows),route=cohorts[name]['domain_route']['all'])),flush=True)
            finally:hook.remove()
            unchanged={arm:head.state_digest(runtime[arm].state_dict())==runtime['identity'][arm] for arm in ['A','B']};assert all(unchanged.values())
            ready=r.READ(ROOT/plan['paths']['readiness']);nonoverlap={}
            for name in REFS:
                checks=ready['overlap_summary'][key][name]
                excluded={row['development_id'] for field in ['identity','capture_session','raw500','normalized'] for row in checks[field]}
                selected=[row for row in cohorts[name]['rows'] if row['id'] not in excluded]
                nonoverlap[name]=dict(original_n=len(cohorts[name]['rows']),excluded_n=len(excluded),excluded_ids=sorted(excluded),
                    descriptive_only=True,full_cohort_criteria_unchanged=True,**summarize(selected,policy,False))
                assert len(selected)==EXPECTED[name]-len(excluded)
            results[key]=dict(cohorts=cohorts,strict_nonoverlap_source=nonoverlap,decision=decide(cohorts),operating_point=policy,model_identity=runtime['identity'],
                weights_and_buffers_unchanged=unchanged,gate_sha256=r.sha256(ROOT/plan['per_seed'][key]['gate']))
            del runtime,A,B
    features=[v for v in inference if v['arm']=='A_features'];new_B=[v for v in inference if v['arm']=='B']
    assert len(features)==27 and sum(v['n'] for v in features)==3720 and sum(v['batches'] for v in features)==696
    assert len(new_B)==3 and sum(v['n'] for v in new_B)==sum(v['batches'] for v in new_B)==63
    for path,digest in plan['sources_sha256'].items():assert r.sha256(ROOT/path)==digest,path
    assert r.sha256(output/'frozen_evaluation_identity.json')==identity_sha
    ac=r.READ(ROOT/plan['paths']['AC_readout']);aggregate=dict(
        source_strict_passed=all(v['decision']['source_strict_passed'] for v in results.values()),
        source_historical_passed=all(v['decision']['source_historical_passed'] for v in results.values()),
        existing_native_passed=all(v['decision']['existing_native_passed'] for v in results.values()),
        AC_partial_retention_passed=all(v['decision']['AC_partial_retention_passed'] for v in results.values()),
        all_declared_checks_passed=all(v['decision']['all_declared_checks_passed'] for v in results.values()))
    readout=dict(status='domain_selector_development_readout_complete',completed_utc=datetime.now(timezone.utc).isoformat(),seeds=results,aggregate_decision=aggregate,
        inference=inference,new_A_feature_rows=3720,new_A_feature_batches=696,new_AC_B_rows=63,new_AC_B_batches=63,
        scored_rows_per_seed=1240,scored_rows_total=3720,existing_B_U_encoder_forwards_repeated=0,
        evaluation_plan_sha256=r.sha256(plan_path),frozen_evaluation_identity_sha256=identity_sha,sources_sha256=plan['sources_sha256'],
        sources_unchanged_at_end=True,all_TRAIN_gates_frozen_before_feature_extraction=True,
        AC_partial=dict(registered_sessions=24,admitted_sessions=21,known=9,outside=12,missing=ac['missing_or_failed_sessions'],pair_coverage=ac['pair_coverage']),
        cost_measurement_performed=False,cost_scope_separate=plan['cost'],prior_U_source_guard_failures_preserved=True,
        new_gate_fits_in_this_evaluation=0,new_expert_fits=0,new_captures=0,new_calibrations=0,final_test_opened=False,policy_adopted=False,
        limitations=['Previously observed development cohorts; no independent generalization estimate.',
            'Full May58/512 and QUIC1/512 rows perseed have exact TRAIN input matches despite distinct IDs. Full source guards stay unchanged; additional strict-nonoverlap counts are descriptive only.',
            'Three gates share the same development inputs; seeds do not add independent sessions.',
            'Domain provenance is TRAIN target, not an inference input. Dataset/collector artifacts may explain successful separation.',
            'AC mobile YouTube is missing; no replacement or implicit model success/failure.',
            'Readout selects cached expert outputs after one new A feature pass. Deployment cost requires the separate actual serial benchmark.'],total_seconds=time.perf_counter()-started)
    write(HERE/'readout.json',readout);write(HERE/'decision.json',dict(status='domain_selector_development_decision_complete',**aggregate,
        seeds={s:v['decision'] for s,v in results.items()},readout_sha256=r.sha256(HERE/'readout.json'),policy_adopted=False,final_test_opened=False))
    print(json.dumps(dict(status=readout['status'],aggregate=aggregate,readout_sha256=r.sha256(HERE/'readout.json'))))


if __name__=='__main__':
    parser=argparse.ArgumentParser();mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--prepare-plan',action='store_true');mode.add_argument('--execute',action='store_true')
    args=parser.parse_args();prepare_plan() if args.prepare_plan else execute()
