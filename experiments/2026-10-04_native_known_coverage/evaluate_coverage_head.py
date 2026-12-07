"""S terminal-head development evaluation with fixed original policy and cached controls."""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import copy
import importlib.util
import json
import sys
import time
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
L_EVALUATOR = HERE.parent/'2026-10-04_full_source_head/evaluate_full_source_head.py'
spec = importlib.util.spec_from_file_location('S_immutable_L_evaluation',L_EVALUATOR)
L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
r,calibration,prior,head = L.r,L.calibration,L.prior,L.head
write,relative,array_sha = L.write,L.relative,L.array_sha
OLD = ['native','new_native','fresh_native','202505','QUIC22_Week47']
COHORTS = OLD+['O_cloud','R_known']
EXPECTED = dict(native=15,new_native=17,fresh_native=48,**{'202505':512,'QUIC22_Week47':512},O_cloud=46,R_known=24)


def summary(rows):
    groups=dict(all=rows,known=[row for row in rows if row['y']>=0],outside=[row for row in rows if row['y']<0])
    for field in ['service','mode','adaptation_group']:
        for value in sorted({row[field] for row in rows if field in row}):
            groups[field+'='+value]=[row for row in rows if row.get(field)==value]
    arms=list(rows[0]['models'])
    controls=[arm for arm in ['A_original','B_source_continuation','B','L'] if arm in arms]
    return dict(summaries={name:{arm:prior.count(selected,arm) for arm in arms} for name,selected in groups.items()},
        paired={name:{before+'_to_S':prior.paired(selected,before,'S') for before in controls} for name,selected in groups.items()})


def compare(rows,before='L'):
    a,b=prior.count(rows,before),prior.count(rows,'S')
    return dict(before=a,after=b,delta={key:b[key]-a[key] for key in a},paired=prior.paired(rows,before,'S'))


def decide(cohorts):
    # Preserve every original L B-source/G-native/I-retention predicate exactly.
    inherited={name:dict(rows=copy.deepcopy(cohorts[name]['rows'])) for name in OLD}
    for cohort in inherited.values():
        for row in cohort['rows']:
            row['models']['L']=copy.deepcopy(row['models']['S'])
    original=L.decide_seed(inherited)
    for section in ['source_preservation','native_preservation_vs_G','I_known_retention']:
        original[section]['after']='S'
    matched={}
    for name in ['fresh_native','O_cloud']:
        rows=cohorts[name]['rows']; known=compare([row for row in rows if row['y']>=0])
        known['checks']=dict(raw_loss_at_most_one=known['delta']['argmax_correct']>=-1,
            correct_accept_loss_at_most_one=known['delta']['correct_accepts']>=-1)
        outside=[row for row in rows if row['y']<0]
        groups=dict(all=outside,training_services=[row for row in outside if row['service'] in ['cloudflare','discord','python']],
            Bing=[row for row in outside if row['service']=='bing'])
        for mode in ['fullpage','document_only']:
            groups[mode]=[row for row in outside if row['mode']==mode]
        unknown={group:compare(selected) for group,selected in groups.items()}
        for group in unknown.values(): group['passed']=group['delta']['unknown_accepts']<=0
        matched[name]=dict(known=known,outside_groups=unknown,
            passed=all(known['checks'].values()) and all(group['passed'] for group in unknown.values()))
    retention={}
    for group in ['source_known_native_unadapted','native_adapted_control']:
        selected=[row for row in cohorts['R_known']['rows'] if row['adaptation_group']==group]
        assert len(selected)==12 and all(row['y']>=0 for row in selected)
        value=compare(selected)
        target=group=='source_known_native_unadapted'
        minimum=1 if target else -1
        value['checks']=dict(raw_gain_at_least_one=value['delta']['argmax_correct']>=minimum,
            correct_accept_gain_at_least_one=value['delta']['correct_accepts']>=minimum,
            wrong_accept_no_increase=value['delta']['wrong_accepts']<=0) if target else dict(
            raw_loss_at_most_one=value['delta']['argmax_correct']>=minimum,
            correct_accept_loss_at_most_one=value['delta']['correct_accepts']>=minimum,
            wrong_accept_no_increase=value['delta']['wrong_accepts']<=0)
        value['passed']=all(value['checks'].values()); retention[group]=value
    return dict(inherited_L_guards_with_S=original,matched_L_native_preservation=matched,R_coverage=retention,
        passed=original['passed'] and all(value['passed'] for value in matched.values()) and all(value['passed'] for value in retention.values()),
        interpretation='All-seed observed-development diagnostic only; R target services were unadapted before S, not after S. No policy adoption or final-test claim.')


def prepare_plan():
    paths=dict(design=relative(HERE/'design.json'),evaluator=relative(Path(__file__)),
        fitter=relative(HERE/'train_coverage_head.py'),fit_plan=relative(HERE/'training_plan.json'),fit_summary=relative(HERE/'runs/summary.json'),
        protocol='experiments/2026-10-03_input_contract/frozen_protocol.json',
        L_evaluator=relative(L_EVALUATOR),L_readout='experiments/2026-10-04_full_source_head/readout.json',
        L_evaluation_plan='experiments/2026-10-04_full_source_head/evaluation_plan.json',
        O_readout='experiments/2026-10-04_independent_environment_development/readout.json',
        O_manifest='experiments/2026-10-04_independent_environment_development/admitted_data/input_manifest.json',
        O_inputs='experiments/2026-10-04_independent_environment_development/admitted_data/inputs.npz',
        R_readout='experiments/2026-10-04_known_retention_development/readout.json',
        R_manifest='experiments/2026-10-04_known_retention_development/admitted_data/input_manifest.json',
        R_inputs='experiments/2026-10-04_known_retention_development/admitted_data/inputs.npz',
        P_decision='experiments/2026-10-04_frozen_head_recalibration/decision.json',
        K_decision='experiments/2026-10-04_frozen_head_consistency/decision.json',
        M_decision='experiments/2026-10-04_full_source_oe_head/decision.json')
    design=r.READ(ROOT/paths['design']); training=r.READ(ROOT/paths['fit_plan'])
    baseline=r.READ(ROOT/paths['L_readout']); l_plan=r.READ(ROOT/paths['L_evaluation_plan'])
    cloud=r.READ(ROOT/paths['O_readout']); known=r.READ(ROOT/paths['R_readout'])
    files=set(paths.values()); cohorts={}
    for name in COHORTS:
        if name in OLD:
            prefix={'native':'old','new_native':'new','fresh_native':'fresh'}.get(name,name)
            input_path=l_plan['paths'][prefix+'_inputs']
            indices=l_plan['selected_indices'][name]
            rows=baseline['seeds']['42']['cohorts'][name]['rows']
            records=[entry for entry in baseline['inference'] if entry['cohort']==name]
            raw_sha=records[0]['raw500_array_sha256']
        else:
            origin,prefix=(cloud,'O') if name=='O_cloud' else (known,'R')
            rows=origin['seeds']['42']['rows']; input_path=paths[prefix+'_inputs']; indices=list(range(len(rows)))
            records=[entry for entry in origin['inference'] if entry['arm']=='L']
            raw_sha=records[0]['raw500_array_sha256']
        files.add(input_path)
        for entry in records: files.add(entry['path'])
        cohorts[name]=dict(input_path=input_path,input_sha256=r.sha256(ROOT/input_path),indices=indices,
            ids=[row['id'] for row in rows],labels=[row['y'] for row in rows],n=len(rows),raw500_array_sha256=raw_sha,
            L_cache_records=records,batch=64 if name in ['202505','QUIC22_Week47'] else 1)
        assert len(rows)==EXPECTED[name] and len(records)==3
    per_seed={}
    for seed in [42,43,44]:
        folder=HERE/f'runs/seed{seed}'; entry={}
        for field,name in [('head','terminal_head.pt'),('summary','summary.json'),('register','fit_register.json'),
            ('result','result.json'),('feature_receipt','feature_receipt.json'),('features','features.npz'),
            ('input_manifest','input_manifest.json'),('targets','source_targets.npz')]:
            entry[field]=relative(folder/name);files.add(entry[field])
        per_seed[str(seed)]=entry
    for module in list(sys.modules.values())+[L]:
        filename=getattr(module,'__file__',None)
        if filename:
            path=Path(filename).resolve()
            if path.is_file() and path.suffix=='.py' and path.is_relative_to(ROOT) and '.venv' not in path.parts: files.add(relative(path))
    sources=dict(training['sources_sha256']);pending=[]
    for path in sorted(files):
        if (ROOT/path).is_file():
            digest=r.sha256(ROOT/path);assert path not in sources or sources[path]==digest
            sources[path]=digest
        else:pending.append(path)
    plan=dict(status='draft_pending_all_terminal_fits' if pending else 'draft_ready_for_evaluation_registration',
        created_utc=datetime.now(timezone.utc).isoformat(),seeds=[42,43,44],arm='S',output_dir='runs/evaluation',
        paths=paths,cohorts=cohorts,per_seed=per_seed,evaluation=design['evaluation'],sources_sha256=sources,pending_paths=pending,
        runtime=dict(device='cpu',dtype='float32',threads=1,interop_threads=1,nnpack=False,native_batch=1,reference_batch=64),
        inference_performed_before_registration=False,new_fits=0,new_calibrations=0,expected_cohort_forwards=21,
        expected_rows_per_seed=1174,expected_total_rows=3522,baseline_forwards_repeated=False,final_test_opened=False,policy_adopted=False,
        registration_instructions='After all three terminal fits complete, register this draft as evaluation_plan.json with status registered_before_model_readout and registered_utc; then execute once')
    write(HERE/'evaluation_plan.draft.json',plan)
    print(json.dumps(dict(status=plan['status'],pending_paths=pending,evaluator_sha256=r.sha256(Path(__file__)))))


def main():
    started=time.monotonic(); plan_path=HERE/'evaluation_plan.json'; plan=r.READ(plan_path)
    assert plan['status']=='registered_before_model_readout' and not plan['pending_paths']
    assert plan['seeds']==[42,43,44] and not plan['inference_performed_before_registration']
    sources=plan['sources_sha256']; paths={key:ROOT/value for key,value in plan['paths'].items()}
    def verify(path,expected=None):
        digest=r.sha256(path);assert sources[relative(path)]==digest and (expected is None or expected==digest),path
        return digest
    for path in sources: verify(ROOT/path)
    assert paths['evaluator'].resolve()==Path(__file__).resolve()
    design,fit_plan,fit_summary,protocol,baseline,cloud,known=[r.READ(paths[key]) for key in
        ['design','fit_plan','fit_summary','protocol','L_readout','O_readout','R_readout']]
    assert design['status']=='registered_before_any_S_capture_or_fit' and design['evaluation']==plan['evaluation']
    assert fit_summary['status']=='training_only_solves_terminal' and set(fit_summary['seeds'])=={'42','43','44'}
    assert fit_summary['plan_sha256']==verify(paths['fit_plan']) and fit_summary['fitter_sha256']==verify(paths['fitter'])
    assert fit_summary['new_head_fits']==3 and fit_summary['new_feature_forward_rows']==24
    assert fit_summary['development_forward_rows']==fit_summary['calibration_fits']==0
    assert datetime.fromisoformat(fit_summary['completed_utc'])<=datetime.fromisoformat(plan['registered_utc'])<=datetime.now(timezone.utc)
    assert not baseline['aggregate_decision']['diagnostic_success']
    for stage in ['K','M','P']:
        decision=r.READ(paths[stage+'_decision']); field='all_declared_count_checks_pass' if stage=='P' else 'diagnostic_success'
        assert decision[field] is False and decision['policy_adopted'] is False
    classes=protocol['class_order'];r.runner.legacy.CLASSES=classes;head.expanded.teacher_lab.legacy.CLASSES=classes
    cohorts={};cache_identity=[]
    for name,entry in plan['cohorts'].items():
        data=calibration.load_npz(ROOT/entry['input_path']);verify(ROOT/entry['input_path'],entry['input_sha256'])
        if name in ['202505','QUIC22_Week47']:
            raw=r.cropped(data['X'],500)
        else:raw=data['X'][entry['indices']]
        labels=data['y'][entry['indices']]
        assert raw.dtype==np.int32 and raw.shape==(EXPECTED[name],3,30) and array_sha(raw)==entry['raw500_array_sha256']
        assert np.array_equal(labels,entry['labels'])
        if name in ['202505','QUIC22_Week47']:assert int((labels>=0).sum())==int((labels<0).sum())==256
        origin=baseline if name in OLD else (cloud if name=='O_cloud' else known)
        seed_rows={key:copy.deepcopy(value['cohorts'][name]['rows'] if name in OLD else value['rows']) for key,value in origin['seeds'].items()}
        for key,rows in seed_rows.items():
            assert [row['id'] for row in rows]==entry['ids'] and [row['y'] for row in rows]==entry['labels']
            assert all(row['split']==('source_reference' if name in ['202505','QUIC22_Week47'] else 'development') for row in rows)
        for record in entry['L_cache_records']:
            verify(ROOT/record['path'],record['sha256']);cache=calibration.load_npz(ROOT/record['path'])
            assert np.array_equal(cache['id'],entry['ids']) and np.array_equal(cache['y'],entry['labels'])
            assert str(cache['source_inputs_sha256'])==entry['input_sha256'] and str(cache['raw500_array_sha256'])==entry['raw500_array_sha256']
            if 'selected_indices' in cache:assert np.array_equal(cache['selected_indices'],entry['indices'])
            key=str(record['seed']); replay=copy.deepcopy(seed_rows[key]);policy=protocol['seeds'][key]['calibration']
            calibration.score_rows(replay,'L_replay',torch.from_numpy(cache['logits']),policy['temperature'],policy['accept_threshold'],classes)
            assert all(all(a['models']['L'][field]==b['models']['L_replay'][field] for field in ['argmax_index','prediction_index','accepted']) for a,b in zip(seed_rows[key],replay))
            cache_identity.append(dict(seed=record['seed'],cohort=name,n=len(replay),L_cached_ID_label_policy_predictions_exact=True,new_model_forwards=0))
        cohorts[name]=dict(X=torch.from_numpy(r.runner.clip(raw)),rows=seed_rows,entry=entry)
    assert set(cohorts)==set(COHORTS) and sum(len(c['X']) for c in cohorts.values())==1174
    assert cloud['admitted_sessions']==46 and not cloud['full_cohort_complete'] and known['admitted_sessions']==24
    output=HERE/plan['output_dir'];output.mkdir(exist_ok=False)
    identity_path=output/'frozen_evaluation_identity.json'
    write(identity_path,dict(frozen_utc=datetime.now(timezone.utc).isoformat(),evaluation_plan_sha256=verify(plan_path) if relative(plan_path) in sources else r.sha256(plan_path),
        design_sha256=verify(paths['design']),fit_summary_sha256=verify(paths['fit_summary']),
        evaluator_sha256=verify(Path(__file__)),cohorts=plan['cohorts'],per_seed=plan['per_seed'],before_model_load=True))
    identity_sha=r.sha256(identity_path);results={};inference=[]
    for seed in plan['seeds']:
        key=str(seed);entry=plan['per_seed'][key];fit=fit_summary['seeds'][key]
        assert r.READ(ROOT/entry['summary'])==fit and fit['status']=='terminal_iterate_recorded'
        fitted=r.READ(ROOT/entry['result']);verify(ROOT/entry['result'],fit['result_sha256'])
        assert fitted['finite_state'] and fitted['failure'] is None and fitted['head_parameters']==8980 and fitted['precision']=='float64'
        assert fitted['settings']==fit_plan['optimizer']==design['training']['optimizer']
        assert fitted['model_selection']=='Sole terminal LBFGS iterate' and fitted['calibration_fits']==fitted['evaluations_performed_on_development']==0
        verify(ROOT/entry['register'],fit['fit_register_sha256']);register=r.READ(ROOT/entry['register'])
        assert register['identity']==fit['identity'] and register['native_allocation']==design['training']['native_allocation']
        assert fit['identity']['plan_sha256']==verify(paths['fit_plan']) and fit['identity']['fitter_sha256']==verify(paths['fitter'])
        receipt=r.READ(ROOT/entry['feature_receipt']);verify(ROOT/entry['feature_receipt'],fit['identity']['feature_receipt_sha256'])
        assert receipt==fit['feature_receipt']==register['feature_receipt'] and receipt['extractor_state_unchanged']
        assert receipt['new_feature_forward_rows']==8 and receipt['new_feature_forward_batches']==1 and receipt['development_forward_rows']==0
        assert receipt['source_target_file_bytes_exact_L'] and receipt['unchanged_L_roles']==[0,2,3]
        assert receipt['classifier_input_reconstruction_max_abs_error']<=1e-6
        verify(ROOT/entry['features'],receipt['feature_file_sha256']);verify(ROOT/entry['input_manifest'],receipt['input_manifest_sha256'])
        verify(ROOT/entry['targets'],receipt['source_targets_sha256']);verify(ROOT/entry['head'],fitted['terminal_head_sha256'])
        info=protocol['seeds'][key]['models']['original'];verify(ROOT/info['checkpoint_path'],info['checkpoint_sha256'])
        initial=torch.load(ROOT/info['checkpoint_path'],map_location='cpu',weights_only=True)
        assert head.state_digest(initial)==receipt['extractor_state_sha256'] and receipt['A_checkpoint_sha256']==info['checkpoint_sha256']
        terminal=torch.load(ROOT/entry['head'],map_location='cpu',weights_only=True);assembled={name:value.clone() for name,value in initial.items()};rounding={}
        for short,shape in [('weight',(20,448)),('bias',(20,))]:
            value=terminal[short];assert value.dtype==torch.float64 and tuple(value.shape)==shape and torch.isfinite(value).all()
            rounded=value.float();error=rounded.double()-value
            rounding[short]=dict(max_abs_error=float(error.abs().max()),l2_error=float(error.norm()),changed_elements=int(torch.count_nonzero(error)),elements=value.numel())
            assembled['backbone.classifier.'+short]=rounded
        assert all(torch.equal(value,initial[name]) for name,value in assembled.items() if name not in head.HEAD)
        model=head.expanded.teacher_lab.make_model(fit_plan['per_seed'][key]['config']);model.load_state_dict(assembled,strict=True);model.eval().requires_grad_(False)
        assert not any(module.training for module in model.modules())
        before=head.state_digest(model.state_dict());policy=protocol['seeds'][key]['calibration'];outputs={}
        for name,c in cohorts.items():
            x,rows,batch=c['X'],copy.deepcopy(c['rows'][key]),c['entry']['batch']
            logits=torch.cat([model(x[i:i+batch]) for i in range(0,len(x),batch)])
            assert logits.shape==(len(rows),20) and logits.dtype==torch.float32 and torch.isfinite(logits).all()
            calibration.score_rows(rows,'S',logits,policy['temperature'],policy['accept_threshold'],classes)
            path=output/f'seed{seed}_S_{name}_logits.npz'
            np.savez_compressed(path,id=np.asarray(c['entry']['ids']),y=np.asarray(c['entry']['labels']),logits=logits.numpy(),
                selected_indices=np.asarray(c['entry']['indices']),source_inputs_sha256=np.asarray(c['entry']['input_sha256']),raw500_array_sha256=np.asarray(c['entry']['raw500_array_sha256']))
            inference.append(dict(seed=seed,arm='S',cohort=name,n=len(rows),batch=batch,batches=(len(rows)+batch-1)//batch,path=relative(path),sha256=r.sha256(path)))
            outputs[name]=dict(rows=rows,**summary(rows))
        assert head.state_digest(model.state_dict())==before
        results[key]=dict(cohorts=outputs,decision=decide(outputs),operating_point=policy,
            S_fit_stop=fit['stop'],terminal_head_sha256=fitted['terminal_head_sha256'],head_rounding_float64_to_float32=rounding,
            nonclassifier_exact_A=True,weights_and_buffers_unchanged=True,assembled_state_sha256=before)
        print(json.dumps(dict(seed=seed,passed=results[key]['decision']['passed'],R_target=results[key]['decision']['R_coverage']['source_known_native_unadapted'])),flush=True)
        del model,initial,terminal,assembled
    assert len(inference)==21 and sum(value['n'] for value in inference)==3522 and r.sha256(identity_path)==identity_sha
    for path in sources:verify(ROOT/path)
    all_passed=all(value['decision']['passed'] for value in results.values())
    result=dict(status='native_known_coverage_development_evaluation_complete',completed_utc=datetime.now(timezone.utc).isoformat(),
        seeds=results,aggregate_decision=dict(diagnostic_success=all_passed,all_seeds_required=True,policy_adopted=False,final_test_opened=False),
        inference=inference,baseline_cache_identity=cache_identity,new_model_cohort_forwards=21,new_model_forward_batches=sum(x['batches'] for x in inference),
        scored_rows_per_seed=1174,scored_rows_total=3522,new_fits=0,training_stage_head_fits=3,new_calibrations=0,new_capture_sessions=0,
        training_rows_scored_during_evaluation=0,baseline_forwards_repeated=False,original_A_policy_unchanged=True,
        prior_L_decision=baseline['aggregate_decision'],prior_K_L_M_P_failures_preserved=True,
        O_admission={field:cloud[field] for field in ['registered_sessions','admitted_sessions','cohort_status','full_cohort_complete','missing_or_failed_sessions']},
        R_admission={field:known[field] for field in ['registered_sessions','admitted_sessions','cohort_status','full_cohort_complete','missing_or_failed_sessions']},
        evaluation_plan_sha256=r.sha256(plan_path),frozen_evaluation_identity_sha256=identity_sha,sources_sha256=sources,sources_unchanged_at_end=True,
        final_test_opened=False,policy_adopted=False,candidate_selected=False,
        limitations=['Observed and repeatedly used development cohorts; R motivated S and is not a final test.',
            'Fresh TRAIN8 support and within-native-group reweighting changed together; no pure count causal claim.',
            'Only frozen heads are fitted; no student model, deployment, new calibration or q30 claim.',
            'All original K/L/M/P failures remain; a success here would only satisfy these development predicates.',
            'O remains a partial46/48 cohort. Three seeds share sessions and do not triple independent sample size.'],total_seconds=time.monotonic()-started)
    write(HERE/'readout.json',result)
    write(HERE/'decision.json',dict(status='native_known_coverage_diagnostic_complete',completed_utc=result['completed_utc'],
        per_seed={key:value['decision'] for key,value in results.items()},diagnostic_success=all_passed,
        prior_K_L_M_P_failures_preserved=True,policy_adopted=False,final_test_opened=False,candidate_selected=False,readout_sha256=r.sha256(HERE/'readout.json')))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);action=parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--prepare-plan',action='store_true');action.add_argument('--execute',action='store_true');args=parser.parse_args()
    if args.prepare_plan:prepare_plan()
    else:
        torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
        with torch.inference_mode(),torch.backends.nnpack.flags(enabled=False):main()
