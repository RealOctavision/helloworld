"""Evaluate fixed Z heads on the exact Y development inputs and operating points."""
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

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
Y_FOLDER=HERE.parent/'2026-10-04_matched_historical_oe'
Y_EVALUATOR=Y_FOLDER/'evaluate_historical_head.py'
spec=importlib.util.spec_from_file_location('Z_immutable_Y_evaluation',Y_EVALUATOR)
Y=importlib.util.module_from_spec(spec);spec.loader.exec_module(Y)
r,calibration,prior,head=Y.r,Y.calibration,Y.prior,Y.head
write,relative,array_sha=Y.write,Y.relative,Y.array_sha
COHORTS,EXPECTED,RUNTIME=Y.COHORTS,Y.EXPECTED,Y.RUNTIME
SOURCE_COHORTS=Y.SOURCE_COHORTS
CRITERIA=dict(
    inherited_global='Original B/G/I/L global guards, unchanged; no repeated S-to-U Instagram gain requirement.',
    U_known='No raw-correct or correct-accept loss and no wrong-accept increase versus U in existing native cohorts and O/R known services.',
    U_outside='No outside-accept increase versus U in any of the seven cohorts.',
    Y_source_known='No source known correct-accept loss versus Y in each of the six seed/cohort cells, and strict correct-accept increase in their aggregate.',
    Y_source_outside='No outside-accept increase versus Y in each of the six source seed/cohort cells.',
    success='All per-seed conditions and aggregate strict source-known correct-accept gain; no independent X-source guard, outside strict-gain condition, native strict-gain condition, adoption, or final test.')


def compare(rows,before):
    a,b=prior.count(rows,before),prior.count(rows,'Z')
    return dict(before=a,after=b,delta={k:b[k]-a[k] for k in a},paired=prior.paired(rows,before,'Z'))


def relabel_guard(value):
    if isinstance(value,dict):
        return {key.replace('_with_Y','_with_Z'):
            ('Z' if key in ['after','evaluated_arm'] and item=='Y' else relabel_guard(item)) for key,item in value.items()}
    if isinstance(value,list):return [relabel_guard(item) for item in value]
    return value


def decide(cohorts):
    # Y alias is isolated to a deep copy; cached X/Y/U predictions stay unchanged.
    alias={name:dict(rows=copy.deepcopy(value['rows'])) for name,value in cohorts.items()}
    for value in alias.values():
        for row in value['rows']:row['models']['Y']=copy.deepcopy(row['models']['Z'])
    base=Y.decide(alias)
    inherited=relabel_guard(base['inherited_U_global_guards_with_Y'])
    inherited['evaluated_arm']='Z'
    inherited['interpretation']='Original B/G/I/L global and U retention applied to Z; no independent X-source or previous strict outside-gain condition.'
    for name,value in inherited['inherited_L_guards_with_Z']['source_preservation']['groups'].items():
        assert value['after']==prior.count(cohorts[name]['rows'],'Z')
    source={}
    for name in SOURCE_COHORTS:
        value=compare(cohorts[name]['rows'],'Y')
        value['checks']=dict(correct_accept_no_loss=value['delta']['correct_accepts']>=0,
                             outside_accept_no_increase=value['delta']['unknown_accepts']<=0)
        value['passed']=all(value['checks'].values());source[name]=value
    known_passed=all(v['checks']['correct_accept_no_loss'] for v in source.values())
    outside_passed=all(v['checks']['outside_accept_no_increase'] for v in source.values())
    known_before=sum(v['before']['correct_accepts'] for v in source.values())
    known_after=sum(v['after']['correct_accepts'] for v in source.values())
    outside_before=sum(v['before']['unknown_accepts'] for v in source.values())
    outside_after=sum(v['after']['unknown_accepts'] for v in source.values())
    inherited_passed=base['global_guards_passed'] and base['U_known_retention_passed'] and base['U_outside_retention_passed']
    return dict(inherited_U_global_guards_with_Z=inherited,
        paired_U_known_retention=relabel_guard(base['paired_U_known_retention']),
        paired_U_outside=relabel_guard(base['paired_U_outside']),
        paired_Y_source=dict(before='Y',after='Z',groups=source,
            known_correct_accept_retained=known_passed,outside_no_increase=outside_passed),
        source_known_correct_accepts=dict(before=known_before,after=known_after,delta=known_after-known_before,n=512,
            strict_increase_required_at_aggregate_across_six_cells=True),
        source_outside=dict(before=outside_before,after=outside_after,delta=outside_after-outside_before,n=512,
            descriptive_aggregate_only=True,strict_aggregate_decrease_required=False),
        global_guards_passed=base['global_guards_passed'],
        U_known_retention_passed=base['U_known_retention_passed'],U_outside_retention_passed=base['U_outside_retention_passed'],
        Y_source_known_retention_passed=known_passed,Y_source_outside_retention_passed=outside_passed,
        passed=inherited_passed and known_passed and outside_passed)


def aggregate_decisions(results):
    fields=['global_guards_passed','U_known_retention_passed','U_outside_retention_passed',
            'Y_source_known_retention_passed','Y_source_outside_retention_passed']
    result={field:all(v['decision'][field] for v in results.values()) for field in fields}
    before=sum(v['decision']['source_known_correct_accepts']['before'] for v in results.values())
    after=sum(v['decision']['source_known_correct_accepts']['after'] for v in results.values())
    outside_before=sum(v['decision']['source_outside']['before'] for v in results.values())
    outside_after=sum(v['decision']['source_outside']['after'] for v in results.values())
    result.update(source_known_correct_accepts_before_Y=before,source_known_correct_accepts_after_Z=after,
        source_known_correct_accepts_delta=after-before,source_known_n=1536,source_known_strict_gain=after>before,
        source_outside_before_Y=outside_before,source_outside_after_Z=outside_after,
        source_outside_delta=outside_after-outside_before,source_outside_n=1536,
        diagnostic_success=all(v['decision']['passed'] for v in results.values()) and after>before,
        all_seeds_required=True,policy_adopted=False,final_test_opened=False)
    return result


def summary(rows):
    value=Y.summary(rows)
    for group,counts in value['summaries'].items():
        if group=='all':selected=rows
        elif group=='known':selected=[r for r in rows if r['y']>=0]
        elif group=='outside':selected=[r for r in rows if r['y']<0]
        else:
            field,key=group.split('=',1);selected=[r for r in rows if r.get(field)==key]
        value['paired'][group].update({arm+'_to_Z':prior.paired(selected,arm,'Z')
            for arm in ['B','B_source_continuation','L','S','U','X','Y'] if arm in counts})
    return value


def kind_descriptors(outputs,metadata):
    result=Y.kind_descriptors(outputs,metadata)
    for name,values in metadata.items():
        for kind in ['background','named']:
            rows=[row for row,meta in zip(outputs[name]['rows'],values) if meta['kind']==kind]
            result[name][kind]['counts']['Z']=prior.count(rows,'Z')
            for arm in ['U','X','Y']:result[name][kind]['paired_'+arm+'_to_Z']=prior.paired(rows,arm,'Z')
    return result


def prepare_plan():
    y_plan=r.READ(Y_FOLDER/'evaluation_plan.json');baseline=r.READ(Y_FOLDER/'readout.json')
    if (HERE/'design.json').exists():assert r.READ(HERE/'design.json')['evaluation_criteria']==CRITERIA
    paths=dict(y_plan['paths'])
    paths['Y_train_manifest']=paths.pop('train_manifest')
    paths['Y_train_inputs']=paths.pop('train_inputs')
    paths.update(design=relative(HERE/'design.json'),evaluator=relative(Path(__file__)),
        fitter=relative(HERE/'train_historical_known_head.py'),fit_plan=relative(HERE/'training_plan.json'),
        fit_summary=relative(HERE/'runs/summary.json'),Y_evaluator=relative(Y_EVALUATOR),
        Y_readout=relative(Y_FOLDER/'readout.json'),Y_evaluation_plan=relative(Y_FOLDER/'evaluation_plan.json'),
        Y_fit_plan=relative(Y_FOLDER/'training_plan.json'),Y_fit_summary=relative(Y_FOLDER/'runs/summary.json'),
        admission=relative(HERE/'admission.json'))
    cohorts=copy.deepcopy(y_plan['cohorts']);files=set(paths.values());per_seed={}
    for name,entry in cohorts.items():
        entry.pop('X_cache_records');entry['Y_cache_records']=[copy.deepcopy(v) for v in baseline['inference'] if v['cohort']==name]
        assert entry['n']==EXPECTED[name] and len(entry['Y_cache_records'])==3
        files.add(entry['input_path']);files.update(v['path'] for v in entry['Y_cache_records'])
    for seed in [42,43,44]:
        folder=HERE/f'runs/seed{seed}'
        per_seed[str(seed)]={field:relative(folder/name) for field,name in [
            ('head','terminal_head.pt'),('summary','summary.json'),('register','fit_register.json'),
            ('result','result.json'),('feature_receipt','feature_receipt.json'),('features','features.npz'),
            ('input_manifest','input_manifest.json'),('targets','source_targets.npz')]}
        admitted=HERE/f'admitted_data/seed{seed}'
        per_seed[str(seed)].update(admitted_manifest=relative(admitted/'input_manifest.json'),admitted_inputs=relative(admitted/'inputs.npz'))
        files.update(per_seed[str(seed)].values())
    for module in list(sys.modules.values())+[Y]:
        filename=getattr(module,'__file__',None)
        if filename:
            path=Path(filename).resolve()
            if path.is_file() and path.suffix=='.py' and path.is_relative_to(ROOT) and '.venv' not in path.parts:files.add(relative(path))
    sources=dict(y_plan['sources_sha256'])
    if (HERE/'training_plan.json').exists():
        for path,digest in r.READ(HERE/'training_plan.json')['sources_sha256'].items():
            assert path not in sources or sources[path]==digest;sources[path]=digest
    pending=[]
    for path in sorted(files):
        if (ROOT/path).is_file():
            digest=r.sha256(ROOT/path);assert path not in sources or sources[path]==digest;sources[path]=digest
        else:pending.append(path)
    plan=dict(status='draft_pending_all_terminal_fits' if pending else 'draft_ready_for_evaluation_registration',
        created_utc=datetime.now(timezone.utc).isoformat(),seeds=[42,43,44],arm='Z',output_dir='runs/evaluation',
        paths=paths,cohorts=cohorts,per_seed=per_seed,evaluation_criteria=CRITERIA,sources_sha256=sources,
        pending_paths=pending,runtime=RUNTIME,inference_performed_before_registration=False,
        new_fits=0,new_calibrations=0,expected_cohort_forwards=21,expected_forward_batches=498,
        expected_rows_per_seed=1174,expected_total_rows=3522,baseline_forwards_repeated=False,final_test_opened=False,policy_adopted=False,
        registration_instructions='Refresh after final Z design and all three terminal fits; root reviews and registers before one execution.')
    write(HERE/'evaluation_plan.draft.json',plan)
    print(json.dumps(dict(status=plan['status'],pending_paths=pending,evaluator_sha256=r.sha256(Path(__file__)))))


def verify_training_receipt(receipt,fit,fit_plan,key,paths,verify):
    entry=fit_plan['per_seed'][key]
    admission=r.READ(paths['admission']);manifest=r.READ(ROOT/entry['train_manifest'])
    assert admission['status']=='admitted' and admission['training_eligible'] and admission['quota_complete']
    assert admission['historical_novelty_passed'] and admission['input_preservation_passed'] and admission['same_selected_IDs_all_seeds']
    assert receipt['admission_sha256']==fit['identity']['admission_sha256']==verify(paths['admission'])
    assert receipt['admitted_inputs_sha256']==fit['identity']['admitted_inputs_sha256']==verify(ROOT/entry['train_inputs'])
    assert receipt['admitted_manifest_sha256']==fit['identity']['admitted_manifest_sha256']==verify(ROOT/entry['train_manifest'])
    preservation=admission['per_seed'][key]['input_preservation']
    assert receipt['admission_preservation_proof']==preservation==manifest['input_preservation']
    assert preservation['unchanged_rows']==96000
    for field in ['unchanged_augmented_raw_exact','unchanged_raw500_exact','unchanged_normalized_exact',
                  'full_mask_exact','full_factors_exact','full_labels_exact','full_mixture_reconstruction_matches_selected','base_and_actual_internal_unique']:
        assert preservation[field]
    assert preservation['full_mask_count']==25000
    assert receipt['source_known_rows']==100000 and receipt['replaced_known_rows']==4000 and receipt['unchanged_known_rows']==96000
    assert receipt['known_class_counts']==preservation['class_counts']==[5000]*20
    assert receipt['replacement_class_counts']==preservation['replaced_per_class']==[200]*20
    assert receipt['replacement_augmented_per_class']==preservation['replaced_masked_per_class']==[50]*20
    assert receipt['replacement_clean_per_class']==preservation['replaced_unmasked_per_class']==[150]*20
    assert receipt['explicit_input_index_to_group0_mapping'] and receipt['labels_weights_and_group_order_unchanged']
    assert receipt['unchanged_known']['rows']==96000
    assert all(receipt['unchanged_known'][field] for field in ['features_exact','A_logits_exact','target_logp_exact','metadata_exact'])
    assert set(receipt['unchanged_Y_roles'])=={'1','2','3'}
    assert [receipt['unchanged_Y_roles'][str(role)]['rows'] for role in [1,2,3]]==[46,10000,24]
    assert all(v['features_labels_weights_metadata_and_order_exact'] for v in receipt['unchanged_Y_roles'].values())
    assert receipt['all_rows_TRAIN'] and receipt['shape']==[110070,448]
    assert receipt['new_feature_forward_rows']==receipt['new_A_target_rows']==4000 and receipt['new_feature_forward_batches']==63
    assert receipt['feature_and_target_forward_shared'] and receipt['target_only_forward_rows']==receipt['target_only_forward_batches']==0
    assert receipt['target_precision']=='float64' and receipt['target_temperature']==2.
    assert receipt['target_formula']==fit_plan['replacement_rule']['target_arithmetic']
    assert receipt['new_target_rows_mapped_to_same_replaced_features']
    assert receipt['raw500_not_recropped_or_rescaled'] and receipt['clip_applied_once_to_admitted_inputs']
    assert receipt['development_forward_rows']==receipt['calibration_fits']==0
    assert receipt['Y_feature_file_sha256']==verify(ROOT/entry['Y_features'])
    assert receipt['Y_source_targets_sha256']==verify(ROOT/entry['Y_targets'])


def main():
    started=time.monotonic();plan_path=HERE/'evaluation_plan.json';plan=r.READ(plan_path)
    assert plan['status']=='registered_before_model_readout' and not plan['pending_paths']
    assert plan['arm']=='Z' and plan['seeds']==[42,43,44] and plan['runtime']==RUNTIME
    assert plan['evaluation_criteria']==CRITERIA and not plan['inference_performed_before_registration']
    sources=plan['sources_sha256'];paths={key:ROOT/value for key,value in plan['paths'].items()}
    def verify(path,expected=None):
        digest=r.sha256(path)
        assert sources[relative(path)]==digest and (expected is None or expected==digest),path
        return digest
    for path in sources:verify(ROOT/path)
    assert paths['evaluator'].resolve()==Path(__file__).resolve()
    design,fit_plan,fit_summary,protocol,baseline,y_plan,y_fit=[r.READ(paths[key]) for key in
        ['design','fit_plan','fit_summary','protocol','Y_readout','Y_evaluation_plan','Y_fit_summary']]
    assert design['status'].startswith('registered_') and fit_plan['status']=='registered_before_training'
    assert design['evaluation_criteria']==plan['evaluation_criteria']==CRITERIA
    assert fit_summary['status']=='training_only_solves_terminal' and set(fit_summary['seeds'])=={'42','43','44'}
    assert fit_summary['plan_sha256']==verify(paths['fit_plan']) and fit_summary['fitter_sha256']==verify(paths['fitter'])
    replaced=design['selection']['planned_historical_rows']
    assert replaced==4000 and design['selection']['planned_historical_rows_per_class']==200
    assert fit_summary['new_head_fits']==3 and fit_summary['new_feature_forward_rows']==3*replaced
    assert fit_summary['new_feature_forward_batches']==3*((replaced+63)//64)
    assert fit_summary['new_A_target_rows']==3*replaced and fit_summary['feature_and_target_forward_shared']
    assert fit_summary['target_only_forward_rows']==fit_summary['target_only_forward_batches']==0
    assert fit_summary['unchanged_Y_roles']==[1,2,3] and fit_summary['nonreplaced_known_features_and_targets_exact']
    assert fit_summary['development_forward_rows']==fit_summary['calibration_fits']==fit_summary['new_captures']==0
    assert datetime.fromisoformat(fit_summary['completed_utc'])<=datetime.fromisoformat(plan['registered_utc'])<=datetime.now(timezone.utc)
    assert not baseline['aggregate_decision']['diagnostic_success'] and not baseline['policy_adopted'] and not baseline['final_test_opened']
    assert fit_plan['optimizer']==r.READ(paths['Y_fit_plan'])['optimizer']
    assert fit_plan['consistency']==dict(temperature=2.,coefficient=.5,source_known_draw_denominator=100000,outside_anchor=False)
    assert fit_plan['role_weights']==[.75,.25,.075,.025]
    classes=protocol['class_order'];r.runner.legacy.CLASSES=classes;head.expanded.teacher_lab.legacy.CLASSES=classes
    cohorts={};cache_identity=[]
    for name,entry in plan['cohorts'].items():
        for field in ['input_path','input_sha256','indices','ids','labels','n','raw500_array_sha256','batch']:
            assert entry[field]==y_plan['cohorts'][name][field]
        data=calibration.load_npz(ROOT/entry['input_path']);verify(ROOT/entry['input_path'],entry['input_sha256'])
        raw=r.cropped(data['X'],500) if name in SOURCE_COHORTS else data['X'][entry['indices']]
        assert raw.dtype==np.int32 and raw.shape==(EXPECTED[name],3,30) and array_sha(raw)==entry['raw500_array_sha256']
        assert np.array_equal(data['y'][entry['indices']],entry['labels'])
        seed_rows={key:copy.deepcopy(value['cohorts'][name]['rows']) for key,value in baseline['seeds'].items()}
        for key,rows in seed_rows.items():
            assert [row['id'] for row in rows]==entry['ids'] and [row['y'] for row in rows]==entry['labels']
            assert all(row['split']==('source_reference' if name in SOURCE_COHORTS else 'development') for row in rows)
            assert all('U' in row['models'] and 'X' in row['models'] and 'Y' in row['models'] and 'Z' not in row['models'] for row in rows)
        for record in entry['Y_cache_records']:
            assert record in baseline['inference'] and record['arm']=='Y' and record['cohort']==name and record['batch']==entry['batch']
            verify(ROOT/record['path'],record['sha256']);cache=calibration.load_npz(ROOT/record['path'])
            assert np.array_equal(cache['id'],entry['ids']) and np.array_equal(cache['y'],entry['labels'])
            assert np.array_equal(cache['selected_indices'],entry['indices'])
            assert str(cache['source_inputs_sha256'])==entry['input_sha256'] and str(cache['raw500_array_sha256'])==entry['raw500_array_sha256']
            key=str(record['seed']);replay=copy.deepcopy(seed_rows[key]);policy=protocol['seeds'][key]['calibration']
            assert policy==baseline['seeds'][key]['operating_point']
            calibration.score_rows(replay,'Y_replay',torch.from_numpy(cache['logits']),policy['temperature'],policy['accept_threshold'],classes)
            assert all(a['models']['Y']==b['models']['Y_replay'] for a,b in zip(seed_rows[key],replay))
            cache_identity.append(dict(seed=record['seed'],cohort=name,n=len(replay),
                Y_cached_ID_label_policy_predictions_exact=True,new_model_forwards=0))
        cohorts[name]=dict(X=torch.from_numpy(r.runner.clip(raw)),rows=seed_rows,entry=entry)
    assert set(cohorts)==set(COHORTS) and len(cache_identity)==21 and sum(len(c['X']) for c in cohorts.values())==1174
    kind_metadata=Y.X.outside_kind_metadata(plan,verify)
    output=HERE/plan['output_dir'];output.parent.mkdir(parents=True,exist_ok=True);output.mkdir(exist_ok=False)
    identity_path=output/'frozen_evaluation_identity.json'
    write(identity_path,dict(frozen_utc=datetime.now(timezone.utc).isoformat(),evaluation_plan_sha256=r.sha256(plan_path),
        design_sha256=verify(paths['design']),fit_summary_sha256=verify(paths['fit_summary']),
        Y_readout_sha256=verify(paths['Y_readout']),evaluator_sha256=verify(Path(__file__)),
        cohorts=plan['cohorts'],per_seed=plan['per_seed'],before_model_load=True))
    identity_sha=r.sha256(identity_path);results={};inference=[]
    for seed in plan['seeds']:
        key=str(seed);entry=plan['per_seed'][key];fit=fit_summary['seeds'][key]
        assert r.READ(ROOT/entry['summary'])==fit and fit['status']=='terminal_iterate_recorded'
        fitted=r.READ(ROOT/entry['result']);verify(ROOT/entry['result'],fit['result_sha256'])
        assert fitted['finite_state'] and fitted['failure'] is None and fitted['head_parameters']==8980 and fitted['precision']=='float64'
        assert fitted['settings']==fit_plan['optimizer']
        assert fitted['model_selection']=='Sole terminal LBFGS iterate' and fitted['calibration_fits']==fitted['evaluations_performed_on_development']==0
        verify(ROOT/entry['register'],fit['fit_register_sha256']);register=r.READ(ROOT/entry['register'])
        assert register['identity']==fit['identity']
        assert fit['identity']['plan_sha256']==verify(paths['fit_plan']) and fit['identity']['fitter_sha256']==verify(paths['fitter'])
        assert fit['identity']['design_sha256']==verify(paths['design'])
        assert fit['identity']['Y_plan_sha256']==verify(paths['Y_fit_plan']) and fit['identity']['Y_summary_sha256']==verify(paths['Y_fit_summary'])
        assert fit['identity']['Y_terminal_head_sha256']==baseline['seeds'][key]['terminal_head_sha256']
        receipt=r.READ(ROOT/entry['feature_receipt']);verify(ROOT/entry['feature_receipt'],fit['identity']['feature_receipt_sha256'])
        assert receipt==fit['feature_receipt']==register['feature_receipt'] and receipt['extractor_state_unchanged']
        verify_training_receipt(receipt,fit,fit_plan,key,paths,verify)
        assert receipt['extractor_state_sha256']==y_fit['seeds'][key]['feature_receipt']['extractor_state_sha256']
        verify(ROOT/entry['features'],receipt['feature_file_sha256']);verify(ROOT/entry['input_manifest'],receipt['input_manifest_sha256'])
        verify(ROOT/entry['targets'],receipt['source_targets_sha256']);verify(ROOT/entry['head'],fitted['terminal_head_sha256'])
        info=protocol['seeds'][key]['models']['original'];verify(ROOT/info['checkpoint_path'],info['checkpoint_sha256'])
        initial=torch.load(ROOT/info['checkpoint_path'],map_location='cpu',weights_only=True)
        assert head.state_digest(initial)==receipt['extractor_state_sha256'] and receipt['A_checkpoint_sha256']==info['checkpoint_sha256']
        terminal=torch.load(ROOT/entry['head'],map_location='cpu',weights_only=True)
        assembled={name:value.clone() for name,value in initial.items()};rounding={}
        for short,shape in [('weight',(20,448)),('bias',(20,))]:
            value=terminal[short];assert value.dtype==torch.float64 and tuple(value.shape)==shape and torch.isfinite(value).all()
            rounded=value.float();error=rounded.double()-value
            rounding[short]=dict(max_abs_error=float(error.abs().max()),l2_error=float(error.norm()),
                changed_elements=int(torch.count_nonzero(error)),elements=value.numel())
            assembled['backbone.classifier.'+short]=rounded
        assert all(torch.equal(value,initial[name]) for name,value in assembled.items() if name not in head.HEAD)
        model=head.expanded.teacher_lab.make_model(fit_plan['per_seed'][key]['config'])
        model.load_state_dict(assembled,strict=True);model.eval().requires_grad_(False)
        assert not any(module.training for module in model.modules())
        before=head.state_digest(model.state_dict());policy=protocol['seeds'][key]['calibration'];outputs={}
        for name,c in cohorts.items():
            x,rows,batch=c['X'],copy.deepcopy(c['rows'][key]),c['entry']['batch']
            logits=torch.cat([model(x[i:i+batch]) for i in range(0,len(x),batch)])
            assert logits.shape==(len(rows),20) and logits.dtype==torch.float32 and torch.isfinite(logits).all()
            calibration.score_rows(rows,'Z',logits,policy['temperature'],policy['accept_threshold'],classes)
            assert all(all(row['models'][arm]==value for arm,value in old['models'].items()) for row,old in zip(rows,c['rows'][key]))
            path=output/f'seed{seed}_Z_{name}_logits.npz'
            np.savez_compressed(path,id=np.asarray(c['entry']['ids']),y=np.asarray(c['entry']['labels']),logits=logits.numpy(),
                selected_indices=np.asarray(c['entry']['indices']),source_inputs_sha256=np.asarray(c['entry']['input_sha256']),
                raw500_array_sha256=np.asarray(c['entry']['raw500_array_sha256']))
            inference.append(dict(seed=seed,arm='Z',cohort=name,n=len(rows),batch=batch,
                batches=(len(rows)+batch-1)//batch,path=relative(path),sha256=r.sha256(path)))
            outputs[name]=dict(rows=rows,**summary(rows))
        assert head.state_digest(model.state_dict())==before
        results[key]=dict(cohorts=outputs,decision=decide(outputs),operating_point=policy,
            Z_fit_stop=fit['stop'],outside_kind_descriptors=kind_descriptors(outputs,kind_metadata),terminal_head_sha256=fitted['terminal_head_sha256'],
            head_rounding_float64_to_float32=rounding,nonclassifier_exact_A=True,
            weights_and_buffers_unchanged=True,assembled_state_sha256=before)
        print(json.dumps(dict(seed=seed,global_guards_passed=results[key]['decision']['global_guards_passed'],
            passed=results[key]['decision']['passed'],source_known=results[key]['decision']['source_known_correct_accepts'],source_outside=results[key]['decision']['source_outside'])),flush=True)
        del model,initial,terminal,assembled
    assert len(inference)==21 and sum(v['n'] for v in inference)==3522 and sum(v['batches'] for v in inference)==498
    assert r.sha256(identity_path)==identity_sha
    for path in sources:verify(ROOT/path)
    aggregate=aggregate_decisions(results)
    result=dict(status='matched_historical_known_development_evaluation_complete',completed_utc=datetime.now(timezone.utc).isoformat(),
        seeds=results,aggregate_decision=aggregate,inference=inference,baseline_cache_identity=cache_identity,
        new_model_cohort_forwards=21,new_model_forward_batches=498,scored_rows_per_seed=1174,scored_rows_total=3522,
        new_fits=0,training_stage_head_fits=3,new_calibrations=0,new_capture_sessions=0,
        training_rows_scored_during_evaluation=0,baseline_forwards_repeated=False,original_A_policy_unchanged=True,
        prior_Y_decision=baseline['aggregate_decision'],prior_K_L_M_P_S_U_X_Y_failures_preserved=True,
        outside_kind_metadata=kind_metadata,outside_kind_descriptors_are_decision_free=True,
        O_admission=baseline['O_admission'],R_admission=baseline['R_admission'],
        evaluation_plan_sha256=r.sha256(plan_path),frozen_evaluation_identity_sha256=identity_sha,
        sources_sha256=sources,sources_unchanged_at_end=True,final_test_opened=False,policy_adopted=False,candidate_selected=False,
        limitations=['Repeated development readout; no fresh final-test claim.',
            'Only4% of source-known inputs are replaced; class counts and the complete SIZE mask are fixed. This is not globally unseen data or a pure time effect.',
            'Y-source correct-accept no-loss and outside no-increase apply percell; strict known correct-accept gain applies only to the six-cell aggregate.',
            'Earlier failures remain; O partial46/48 and shared three-seed sessions remain unchanged.'],total_seconds=time.monotonic()-started)
    write(HERE/'readout.json',result)
    write(HERE/'decision.json',dict(status='matched_historical_known_diagnostic_complete',completed_utc=result['completed_utc'],
        per_seed={key:value['decision'] for key,value in results.items()},**aggregate,
        prior_K_L_M_P_S_U_X_Y_failures_preserved=True,candidate_selected=False,readout_sha256=r.sha256(HERE/'readout.json')))


def check_saved_control():
    baseline=r.READ(Y_FOLDER/'readout.json');before=json.dumps(baseline,sort_keys=True);results={}
    for seed,value in baseline['seeds'].items():
        cohorts=copy.deepcopy(value['cohorts'])
        for cohort in cohorts.values():
            for row in cohort['rows']:row['models']['Z']=copy.deepcopy(row['models']['Y'])
        result=decide(cohorts);results[seed]=dict(decision=result)
        for field in ['global_guards_passed','U_known_retention_passed','U_outside_retention_passed']:
            assert result[field]==value['decision'][field]
        assert result['Y_source_known_retention_passed'] and result['Y_source_outside_retention_passed']
        assert result['source_known_correct_accepts']['delta']==result['source_outside']['delta']==0
        assert all(row['models']['Z']==row['models']['Y'] for c in cohorts.values() for row in c['rows'])
    aggregate=aggregate_decisions(results)
    assert not aggregate['source_known_strict_gain'] and not aggregate['diagnostic_success']
    assert json.dumps(baseline,sort_keys=True)==before
    print(json.dumps(dict(status='saved_Y_as_Z_control_passed',seeds=[42,43,44],inherited_and_U_guards_exact=True,
        Y_source_no_loss_checks_passed=True,strict_known_gain_rejected=True,source_rows_unchanged=True,
        new_predictions=0,new_model_forwards=0)))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);action=parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--prepare-plan',action='store_true');action.add_argument('--execute',action='store_true')
    action.add_argument('--check-saved-control',action='store_true');args=parser.parse_args()
    if args.prepare_plan:prepare_plan()
    elif args.check_saved_control:check_saved_control()
    else:
        torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
        with torch.inference_mode(),torch.backends.nnpack.flags(enabled=False):main()
