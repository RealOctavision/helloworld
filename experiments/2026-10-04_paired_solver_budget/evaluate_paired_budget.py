"""Read both fixed AA terminal arms on the same development inputs; no selection."""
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
Z_FOLDER=HERE.parent/'2026-10-04_matched_historical_known'
Z_EVALUATOR=Z_FOLDER/'evaluate_historical_known_head.py'
spec=importlib.util.spec_from_file_location('AA_immutable_Z_evaluation',Z_EVALUATOR)
Z=importlib.util.module_from_spec(spec);spec.loader.exec_module(Z)
r,calibration,prior,head=Z.r,Z.calibration,Z.prior,Z.head
write,relative,array_sha=Z.write,Z.relative,Z.array_sha
COHORTS,EXPECTED,RUNTIME,SOURCE_COHORTS=Z.COHORTS,Z.EXPECTED,Z.RUNTIME,Z.SOURCE_COHORTS
ARMS=['Y2000','Z2000']
CRITERIA={'inherited_global': 'Original B/G/I/L global guards, unchanged, reported independently for Y2000 and Z2000.',
 'U_known': 'No raw-correct or correct-accept loss and no wrong-accept increase versus U in existing native cohorts '
            'and O/R known services, for each extended arm.',
 'U_outside': 'No outside-accept increase versus U in any of the seven cohorts, for each extended arm.',
 'own_budget': 'Describe paired counts and flips for Y500-to-Y2000 and Z500-to-Z2000 in every cohort; no additional '
               'success criterion or budget selection.',
 'matched_source_known': 'No source known correct-accept loss from Y2000 to Z2000 in each of the six seed/cohort '
                         'cells, and strict correct-accept increase in their aggregate.',
 'matched_source_outside': 'No outside-accept increase from Y2000 to Z2000 in each of the six source seed/cohort '
                           'cells.',
 'matched_success': 'Existing Z-style diagnostic: all Z2000 global/U conditions and matched source conditions plus '
                    'strict aggregate known gain. Y2000 global/U results are separate diagnostics, not an added AND '
                    'condition.',
 'interpretation': 'Retain all six sole terminal models. No best-budget or best-arm selection, new deployment '
                   'adoption, or final test. Separate numerical-budget effects from the matched data contrast.'}


def compare(rows,before,after):
    a,b=prior.count(rows,before),prior.count(rows,after)
    return dict(before=a,after=b,delta={k:b[k]-a[k] for k in a},paired=prior.paired(rows,before,after))


def relabel(value,mapping):
    if isinstance(value,dict):
        result={}
        for key,item in value.items():
            newkey=key
            for before,after in mapping.items():newkey=newkey.replace(before,after)
            if key in ['before','after','evaluated_arm'] and isinstance(item,str):item=mapping.get(item,item)
            result[newkey]=relabel(item,mapping)
        return result
    if isinstance(value,list):return [relabel(item,mapping) for item in value]
    return value


def guard_alias(cohorts,after,before=None):
    # No cached Y/Z field is mutated outside this detached guard input.
    alias={name:dict(rows=copy.deepcopy(value['rows'])) for name,value in cohorts.items()}
    for value in alias.values():
        for row in value['rows']:
            old=copy.deepcopy(row['models'])
            row['models']['Z']=old[after]
            if before is not None:row['models']['Y']=old[before]
    return Z.decide(alias)


def arm_guards(cohorts,arm):
    raw=guard_alias(cohorts,arm)
    fields=['inherited_U_global_guards_with_Z','paired_U_known_retention','paired_U_outside',
            'global_guards_passed','U_known_retention_passed','U_outside_retention_passed']
    result=relabel({key:raw[key] for key in fields},{'Z':arm})
    result['evaluated_arm']=arm
    result['all_inherited_guards_passed']=all(raw[key] for key in fields[-3:])
    inherited=result['inherited_U_global_guards_with_'+arm]
    inherited['interpretation']='Original global and U retention guards only; own-budget changes are descriptive.'
    for name,value in inherited['inherited_L_guards_with_'+arm]['source_preservation']['groups'].items():
        assert value['after']==prior.count(cohorts[name]['rows'],arm)
    return result


def own_budget_changes(cohorts,arm):
    before=arm[:1]
    return dict(before=before,after=arm,before_display=before+'500',before_iteration_cap=500,after_iteration_cap=2000,descriptive_only=True,
        cohorts={name:compare(value['rows'],before,arm) for name,value in cohorts.items()})


def decision(cohorts):
    matched=guard_alias(cohorts,'Z2000','Y2000')
    result=dict(arm_guards={arm:arm_guards(cohorts,arm) for arm in ARMS},
        own_budget_changes={arm:own_budget_changes(cohorts,arm) for arm in ARMS},
        matched_data_contrast=relabel(matched,{'Y':'Y2000','Z':'Z2000'}))
    result['matched_data_contrast']['inherited_U_global_guards_with_Z2000']['interpretation']='Existing Z criteria at the matched 2000 cap; no additional Y2000 guard conjunct.'
    return result,matched


def aggregate_decisions(results,raw_matched):
    result=dict(arm_guards={},own_budget_changes={},matched_data_contrast=relabel(
        Z.aggregate_decisions({key:dict(decision=value) for key,value in raw_matched.items()}),{'Y':'Y2000','Z':'Z2000'}),
        budget_selected=False,candidate_selected=False,policy_adopted=False,final_test_opened=False)
    for arm in ARMS:
        result['arm_guards'][arm]={field:all(v['decision']['arm_guards'][arm][field] for v in results.values()) for field in
            ['global_guards_passed','U_known_retention_passed','U_outside_retention_passed','all_inherited_guards_passed']}
        paired={}
        for name in COHORTS:
            values=[v['decision']['own_budget_changes'][arm]['cohorts'][name] for v in results.values()]
            paired[name]={side:{field:sum(v[side][field] for v in values) for field in values[0][side]} for side in ['before','after','delta']}
            paired[name]['paired_counts']={field:sum(v['paired']['counts'][field] for v in values) for field in values[0]['paired']['counts']}
        result['own_budget_changes'][arm]=dict(descriptive_only=True,cohorts=paired,repeated_seed_predictions_not_independent_rows=True)
    return result


def summary(rows):
    value=Z.summary(rows)
    for group,counts in value['summaries'].items():
        if group=='all':selected=rows
        elif group=='known':selected=[r for r in rows if r['y']>=0]
        elif group=='outside':selected=[r for r in rows if r['y']<0]
        else:
            field,key=group.split('=',1);selected=[r for r in rows if r.get(field)==key]
        for before,after in [('Y','Y2000'),('Z','Z2000'),('Y2000','Z2000'),('U','Y2000'),('U','Z2000')]:
            value['paired'][group][before+'_to_'+after]=prior.paired(selected,before,after)
    return value


def kind_descriptors(outputs,metadata):
    result=Z.kind_descriptors(outputs,metadata)
    for name,values in metadata.items():
        for kind in ['background','named']:
            rows=[row for row,meta in zip(outputs[name]['rows'],values) if meta['kind']==kind]
            for arm in ARMS:result[name][kind]['counts'][arm]=prior.count(rows,arm)
            for before,after in [('Y','Y2000'),('Z','Z2000'),('Y2000','Z2000')]:
                result[name][kind]['paired_'+before+'_to_'+after]=prior.paired(rows,before,after)
    return result


def prepare_plan():
    z_plan=r.READ(Z_FOLDER/'evaluation_plan.json');baseline=r.READ(Z_FOLDER/'readout.json')
    if (HERE/'design.json').exists():assert r.READ(HERE/'design.json')['evaluation_criteria']==CRITERIA
    paths=dict(z_plan['paths'])
    paths.update(design=relative(HERE/'design.json'),evaluator=relative(Path(__file__)),
        fitter=relative(HERE/'train_paired_budget.py'),fit_plan=relative(HERE/'training_plan.json'),
        fit_summary=relative(HERE/'runs/summary.json'),Z_evaluator=relative(Z_EVALUATOR),
        Z_readout=relative(Z_FOLDER/'readout.json'),Z_evaluation_plan=relative(Z_FOLDER/'evaluation_plan.json'),
        Z_fit_plan=relative(Z_FOLDER/'training_plan.json'),Z_fit_summary=relative(Z_FOLDER/'runs/summary.json'))
    cohorts=copy.deepcopy(z_plan['cohorts']);files=set(paths.values());per_arm={}
    for name,entry in cohorts.items():
        entry.pop('Y_cache_records');entry['Z_cache_records']=[copy.deepcopy(v) for v in baseline['inference'] if v['cohort']==name]
        assert entry['n']==EXPECTED[name] and len(entry['Z_cache_records'])==3
        files.add(entry['input_path']);files.update(v['path'] for v in entry['Z_cache_records'])
    for arm in ARMS:
        per_arm[arm]={}
        for seed in [42,43,44]:
            folder=HERE/f'runs/{arm}/seed{seed}'
            per_arm[arm][str(seed)]={field:relative(folder/name) for field,name in [
                ('head','terminal_head.pt'),('summary','summary.json'),('register','fit_register.json'),('result','result.json'),('cache_receipt','cache_receipt.json')]}
            files.update(per_arm[arm][str(seed)].values())
    for module in list(sys.modules.values())+[Z]:
        filename=getattr(module,'__file__',None)
        if filename:
            path=Path(filename).resolve()
            if path.is_file() and path.suffix=='.py' and path.is_relative_to(ROOT) and '.venv' not in path.parts:files.add(relative(path))
    sources=dict(z_plan['sources_sha256'])
    if (HERE/'training_plan.json').exists():
        for path,digest in r.READ(HERE/'training_plan.json')['sources_sha256'].items():
            assert path not in sources or sources[path]==digest;sources[path]=digest
    pending=[]
    for path in sorted(files):
        if (ROOT/path).is_file():
            digest=r.sha256(ROOT/path);assert path not in sources or sources[path]==digest;sources[path]=digest
        else:pending.append(path)
    plan=dict(status='draft_pending_all_terminal_fits' if pending else 'draft_ready_for_evaluation_registration',
        created_utc=datetime.now(timezone.utc).isoformat(),seeds=[42,43,44],arms=ARMS,output_dir='runs/evaluation',
        paths=paths,cohorts=cohorts,per_arm=per_arm,evaluation_criteria=CRITERIA,sources_sha256=sources,
        pending_paths=pending,runtime=RUNTIME,inference_performed_before_registration=False,
        new_fits=0,new_calibrations=0,expected_cohort_forwards=42,expected_forward_batches=996,
        expected_rows_per_arm_seed=1174,expected_total_rows=7044,baseline_forwards_repeated=False,
        final_test_opened=False,policy_adopted=False,budget_selected=False,
        registration_instructions='Refresh after all six fixed terminal fits; root reviews and registers before one execution.')
    write(HERE/'evaluation_plan.draft.json',plan)
    print(json.dumps(dict(status=plan['status'],pending_paths=pending,evaluator_sha256=r.sha256(Path(__file__)))))


def verify_all_fits(plan,fit_plan,fit_summary,design,paths,verify):
    assert fit_summary['status']=='paired_training_only_solves_terminal' and set(fit_summary['arms'])==set(ARMS)
    assert fit_summary['plan_sha256']==verify(paths['fit_plan']) and fit_summary['fitter_sha256']==verify(paths['fitter'])
    assert fit_summary['new_head_fits']==6 and fit_summary['new_feature_forward_rows']==fit_summary['new_A_target_rows']==0
    assert fit_summary['new_encoder_forward_batches']==fit_summary['new_captures']==fit_summary['development_forward_rows']==fit_summary['calibration_fits']==0
    assert fit_summary['all_prior_500_history_prefixes_exact'] and fit_summary['all_initial_A_objectives_exact'] and fit_summary['features_and_targets_reused_in_place']
    assert fit_plan['optimizer']==design['contrast']['optimizer']
    assert fit_plan['optimizer']==dict(lr=1.,max_iter=2000,max_eval=4000,tolerance_grad=1e-6,
        tolerance_change=1e-10,history_size=20,line_search_fn='strong_wolfe')
    assert fit_plan['role_weights']==[.75,.25,.075,.025]
    assert fit_plan['consistency']==dict(temperature=2.,coefficient=.5,source_known_draw_denominator=100000,outside_anchor=False)
    fits={}
    for arm in ARMS:
        arm_plan=fit_plan['per_arm'][arm];assert arm_plan['prior_arm']==arm[:1]
        prior_plan=r.READ(ROOT/arm_plan['prior_plan']);prior_summary=r.READ(ROOT/arm_plan['prior_summary'])
        assert {k:v for k,v in fit_plan['optimizer'].items() if k not in ['max_iter','max_eval']}=={k:v for k,v in prior_plan['optimizer'].items() if k not in ['max_iter','max_eval']}
        assert prior_plan['optimizer']['max_iter']==500 and prior_plan['optimizer']['max_eval']==1000
        assert fit_plan['role_weights']==prior_plan['role_weights'] and fit_plan['consistency']==prior_plan['consistency']
        fits[arm]={};assert set(fit_summary['arms'][arm]['seeds'])=={'42','43','44'}
        for key in ['42','43','44']:
            entry=plan['per_arm'][arm][key];fit=fit_summary['arms'][arm]['seeds'][key];source=arm_plan['per_seed'][key]
            assert r.READ(ROOT/entry['summary'])==fit and fit['status']=='terminal_iterate_recorded'
            assert fit['arm']==arm and fit['seed']==int(key) and fit['new_head_fits']==1
            assert fit['new_feature_forward_rows']==fit['new_A_target_rows']==0
            result=r.READ(ROOT/entry['result']);verify(ROOT/entry['result'],fit['result_sha256'])
            assert result['finite_state'] and result['failure'] is None and result['head_parameters']==8980 and result['precision']=='float64'
            assert result['settings']==fit_plan['optimizer'] and result['model_selection']=='Sole terminal LBFGS iterate'
            assert result['calibration_fits']==result['evaluations_performed_on_development']==0
            register=r.READ(ROOT/entry['register']);verify(ROOT/entry['register'],fit['fit_register_sha256'])
            identity=fit['identity'];assert register['identity']==identity
            for field,path in [('plan_sha256',paths['fit_plan']),('fitter_sha256',paths['fitter']),('design_sha256',paths['design']),
                    ('prior_plan_sha256',ROOT/arm_plan['prior_plan']),('prior_summary_sha256',ROOT/arm_plan['prior_summary']),
                    ('prior_terminal_head_sha256',ROOT/source['head']),('feature_file_sha256',ROOT/source['features']),
                    ('input_manifest_sha256',ROOT/source['manifest']),('source_targets_sha256',ROOT/source['targets']),
                    ('prior_feature_receipt_sha256',ROOT/source['feature_receipt']),('cache_receipt_sha256',ROOT/entry['cache_receipt'])]:
                assert identity[field]==verify(path)
            cache_receipt=r.READ(ROOT/entry['cache_receipt']);assert cache_receipt==fit['cache_receipt']==register['cache_receipt']
            assert cache_receipt['status']=='immutable_TRAIN_caches_reused' and cache_receipt['arm']==arm and cache_receipt['prior_arm']==arm[:1]
            assert cache_receipt['shape']==[110070,448] and cache_receipt['cache_features_labels_weights_groups_metadata_exact'] and cache_receipt['all_rows_TRAIN']
            assert cache_receipt['initial_A_TRAIN_readout_exact_prior500'] and result['initial_A_objective_exact_prior500']
            assert cache_receipt['features_not_copied_to_new_artifact'] and cache_receipt['targets_not_copied_to_new_artifact']
            assert all(cache_receipt[field]==0 for field in ['new_feature_forward_rows','new_A_target_rows','new_encoder_forward_batches','target_only_forward_rows','development_forward_rows','calibration_fits'])
            prefix=fit['prior_500_history_prefix'];assert prefix==result['prior_500_history_prefix'] and prefix['exact'] and prefix['first_mismatch'] is None
            assert prefix['compared_closure_count']==prefix['prior_closure_count'] and prefix['excluded_fields']==['elapsed_seconds']
            assert result['comparisons']['A']['total_objective']==cache_receipt['initial_A_objective']
            for field in ['feature_file_sha256','input_manifest_sha256','prior_feature_receipt_sha256','source_targets_sha256','prior_terminal_head_sha256','A_checkpoint_sha256']:
                assert cache_receipt[field]==identity[field]
            assert cache_receipt['paths']=={field:source[field] for field in ['features','manifest','feature_receipt','targets','head','history']}
            prior_receipt=r.READ(ROOT/source['feature_receipt']);prior_fit=prior_summary['seeds'][key]
            assert prior_receipt==prior_fit['feature_receipt'] and prior_receipt['extractor_state_sha256']==cache_receipt['extractor_state_sha256']
            assert identity['feature_file_sha256']==prior_receipt['feature_file_sha256']
            assert identity['input_manifest_sha256']==prior_receipt['input_manifest_sha256']
            assert identity['source_targets_sha256']==prior_receipt['source_targets_sha256']
            assert identity['A_checkpoint_sha256']==source['initial_model']['checkpoint_sha256']==prior_receipt['A_checkpoint_sha256']
            verify(ROOT/source['initial_model']['checkpoint_path'],identity['A_checkpoint_sha256'])
            verify(ROOT/entry['head'],result['terminal_head_sha256'])
            fits[arm][key]=(result,fit,source['config'],prior_receipt)
    return fits


def load_cohorts(plan,baseline,z_plan,protocol,verify):
    cohorts={};cache_identity=[];classes=protocol['class_order']
    for name,entry in plan['cohorts'].items():
        for field in ['input_path','input_sha256','indices','ids','labels','n','raw500_array_sha256','batch']:
            assert entry[field]==z_plan['cohorts'][name][field]
        data=calibration.load_npz(ROOT/entry['input_path']);verify(ROOT/entry['input_path'],entry['input_sha256'])
        raw=r.cropped(data['X'],500) if name in SOURCE_COHORTS else data['X'][entry['indices']]
        assert raw.dtype==np.int32 and raw.shape==(EXPECTED[name],3,30) and array_sha(raw)==entry['raw500_array_sha256']
        assert np.array_equal(data['y'][entry['indices']],entry['labels'])
        seed_rows={key:copy.deepcopy(value['cohorts'][name]['rows']) for key,value in baseline['seeds'].items()}
        for key,rows in seed_rows.items():
            assert [row['id'] for row in rows]==entry['ids'] and [row['y'] for row in rows]==entry['labels']
            assert all(row['split']==('source_reference' if name in SOURCE_COHORTS else 'development') for row in rows)
            assert all(all(arm in row['models'] for arm in ['U','X','Y','Z']) and all(arm not in row['models'] for arm in ARMS) for row in rows)
        for record in entry['Z_cache_records']:
            assert record in baseline['inference'] and record['arm']=='Z' and record['cohort']==name and record['batch']==entry['batch']
            verify(ROOT/record['path'],record['sha256']);cache=calibration.load_npz(ROOT/record['path'])
            assert np.array_equal(cache['id'],entry['ids']) and np.array_equal(cache['y'],entry['labels'])
            assert np.array_equal(cache['selected_indices'],entry['indices'])
            assert str(cache['source_inputs_sha256'])==entry['input_sha256'] and str(cache['raw500_array_sha256'])==entry['raw500_array_sha256']
            key=str(record['seed']);replay=copy.deepcopy(seed_rows[key]);policy=protocol['seeds'][key]['calibration']
            assert policy==baseline['seeds'][key]['operating_point']
            calibration.score_rows(replay,'Z_replay',torch.from_numpy(cache['logits']),policy['temperature'],policy['accept_threshold'],classes)
            assert all(a['models']['Z']==b['models']['Z_replay'] for a,b in zip(seed_rows[key],replay))
            cache_identity.append(dict(seed=record['seed'],cohort=name,n=len(replay),
                Z_cached_ID_label_policy_predictions_exact=True,new_model_forwards=0))
        cohorts[name]=dict(X=torch.from_numpy(r.runner.clip(raw)),rows=seed_rows,entry=entry)
    assert set(cohorts)==set(COHORTS) and len(cache_identity)==21 and sum(len(c['X']) for c in cohorts.values())==1174
    return cohorts,cache_identity


def main():
    started=time.monotonic();plan_path=HERE/'evaluation_plan.json';plan=r.READ(plan_path)
    assert plan['status']=='registered_before_model_readout' and not plan['pending_paths']
    assert plan['arms']==ARMS and plan['seeds']==[42,43,44] and plan['runtime']==RUNTIME
    assert plan['evaluation_criteria']==CRITERIA and not plan['inference_performed_before_registration']
    sources=plan['sources_sha256'];paths={key:ROOT/value for key,value in plan['paths'].items()}
    def verify(path,expected=None):
        digest=r.sha256(path)
        assert sources[relative(path)]==digest and (expected is None or expected==digest),path
        return digest
    for path in sources:verify(ROOT/path)
    assert paths['evaluator'].resolve()==Path(__file__).resolve()
    design,fit_plan,fit_summary,protocol,baseline,z_plan=[r.READ(paths[key]) for key in
        ['design','fit_plan','fit_summary','protocol','Z_readout','Z_evaluation_plan']]
    assert design['status'].startswith('registered_') and fit_plan['status']=='registered_before_training'
    assert design['evaluation_criteria']==plan['evaluation_criteria']==CRITERIA
    fits=verify_all_fits(plan,fit_plan,fit_summary,design,paths,verify)
    assert datetime.fromisoformat(fit_summary['completed_utc'])<=datetime.fromisoformat(plan['registered_utc'])<=datetime.now(timezone.utc)
    assert not baseline['policy_adopted'] and not baseline['final_test_opened']
    classes=protocol['class_order'];r.runner.legacy.CLASSES=classes;head.expanded.teacher_lab.legacy.CLASSES=classes
    cohorts,cache_identity=load_cohorts(plan,baseline,z_plan,protocol,verify)
    kind_metadata=Z.Y.X.outside_kind_metadata(plan,verify)
    output=HERE/plan['output_dir'];output.parent.mkdir(parents=True,exist_ok=True);output.mkdir(exist_ok=False)
    identity_path=output/'frozen_evaluation_identity.json'
    write(identity_path,dict(frozen_utc=datetime.now(timezone.utc).isoformat(),evaluation_plan_sha256=r.sha256(plan_path),
        design_sha256=verify(paths['design']),fit_summary_sha256=verify(paths['fit_summary']),
        Z_readout_sha256=verify(paths['Z_readout']),evaluator_sha256=verify(Path(__file__)),
        cohorts=plan['cohorts'],per_arm=plan['per_arm'],before_model_load=True,all_six_terminal_models_pinned=True))
    identity_sha=r.sha256(identity_path);results={};inference=[];raw_matched={}
    for seed in plan['seeds']:
        key=str(seed);policy=protocol['seeds'][key]['calibration']
        outputs={name:dict(rows=copy.deepcopy(c['rows'][key])) for name,c in cohorts.items()};model_records={}
        for arm in ARMS:
            info=protocol['seeds'][key]['models']['original'];verify(ROOT/info['checkpoint_path'],info['checkpoint_sha256'])
            fitted,fit,config,receipt=fits[arm][key]
            initial=torch.load(ROOT/info['checkpoint_path'],map_location='cpu',weights_only=True)
            assert head.state_digest(initial)==receipt['extractor_state_sha256'] and receipt['A_checkpoint_sha256']==info['checkpoint_sha256']
            entry=plan['per_arm'][arm][key];terminal=torch.load(ROOT/entry['head'],map_location='cpu',weights_only=True)
            assembled={name:value.clone() for name,value in initial.items()};rounding={}
            for short,shape in [('weight',(20,448)),('bias',(20,))]:
                value=terminal[short];assert value.dtype==torch.float64 and tuple(value.shape)==shape and torch.isfinite(value).all()
                rounded=value.float();error=rounded.double()-value
                rounding[short]=dict(max_abs_error=float(error.abs().max()),l2_error=float(error.norm()),
                    changed_elements=int(torch.count_nonzero(error)),elements=value.numel())
                assembled['backbone.classifier.'+short]=rounded
            assert all(torch.equal(value,initial[name]) for name,value in assembled.items() if name not in head.HEAD)
            model=head.expanded.teacher_lab.make_model(config);model.load_state_dict(assembled,strict=True);model.eval().requires_grad_(False)
            assert not any(module.training for module in model.modules());before=head.state_digest(model.state_dict())
            for name,c in cohorts.items():
                x,rows,batch=c['X'],outputs[name]['rows'],c['entry']['batch']
                logits=torch.cat([model(x[i:i+batch]) for i in range(0,len(x),batch)])
                assert logits.shape==(len(rows),20) and logits.dtype==torch.float32 and torch.isfinite(logits).all()
                calibration.score_rows(rows,arm,logits,policy['temperature'],policy['accept_threshold'],classes)
                assert all(all(row['models'][oldarm]==value for oldarm,value in old['models'].items()) for row,old in zip(rows,c['rows'][key]))
                path=output/f'seed{seed}_{arm}_{name}_logits.npz'
                np.savez_compressed(path,id=np.asarray(c['entry']['ids']),y=np.asarray(c['entry']['labels']),logits=logits.numpy(),
                    selected_indices=np.asarray(c['entry']['indices']),source_inputs_sha256=np.asarray(c['entry']['input_sha256']),
                    raw500_array_sha256=np.asarray(c['entry']['raw500_array_sha256']))
                inference.append(dict(seed=seed,arm=arm,cohort=name,n=len(rows),batch=batch,
                    batches=(len(rows)+batch-1)//batch,path=relative(path),sha256=r.sha256(path)))
            assert head.state_digest(model.state_dict())==before
            model_records[arm]=dict(fit_stop=fit['stop'],training_objectives={label:value['total_objective'] for label,value in fitted['comparisons'].items()},
                TRAIN_objective_delta_vs_prior500=fitted['TRAIN_objective_delta_vs_prior500'],prior_500_history_prefix=fit['prior_500_history_prefix'],terminal_head_sha256=fitted['terminal_head_sha256'],
                head_rounding_float64_to_float32=rounding,nonclassifier_exact_A=True,weights_and_buffers_unchanged=True,
                assembled_state_sha256=before,training_result_path=entry['result'],training_result_sha256=r.sha256(ROOT/entry['result']))
            del model,initial,terminal,assembled
        for value in outputs.values():value.update(summary(value['rows']))
        dec,raw=decision(outputs);raw_matched[key]=raw
        results[key]=dict(cohorts=outputs,decision=dec,operating_point=policy,models=model_records,
            outside_kind_descriptors=kind_descriptors(outputs,kind_metadata))
        print(json.dumps(dict(seed=seed,arm_guards={arm:{field:dec['arm_guards'][arm][field] for field in
            ['global_guards_passed','U_known_retention_passed','U_outside_retention_passed']} for arm in ARMS},
            matched_source_known=raw['source_known_correct_accepts'],matched_source_outside=raw['source_outside'],matched_passed=raw['passed'])),flush=True)
    assert len(inference)==42 and sum(v['n'] for v in inference)==7044 and sum(v['batches'] for v in inference)==996
    assert r.sha256(identity_path)==identity_sha
    for path in sources:verify(ROOT/path)
    aggregate=aggregate_decisions(results,raw_matched)
    result=dict(status='paired_solver_budget_development_evaluation_complete',completed_utc=datetime.now(timezone.utc).isoformat(),
        seeds=results,aggregate_decision=aggregate,inference=inference,baseline_cache_identity=cache_identity,
        new_model_cohort_forwards=42,new_model_forward_batches=996,scored_rows_per_arm_seed=1174,scored_rows_total=7044,
        new_fits=0,training_stage_head_fits=6,new_calibrations=0,new_capture_sessions=0,
        training_rows_scored_during_evaluation=0,baseline_forwards_repeated=False,original_A_policy_unchanged=True,
        cached_500_arm_names=dict(Y500='Y',Z500='Z'),prior_Z_decision=baseline['aggregate_decision'],prior_failures_preserved=True,
        outside_kind_metadata=kind_metadata,outside_kind_descriptors_are_decision_free=True,
        O_admission=baseline['O_admission'],R_admission=baseline['R_admission'],
        evaluation_plan_sha256=r.sha256(plan_path),frozen_evaluation_identity_sha256=identity_sha,
        sources_sha256=sources,sources_unchanged_at_end=True,final_test_opened=False,policy_adopted=False,
        candidate_selected=False,budget_selected=False,
        limitations=['Repeated development readout; neither a fresh final test nor independent rows across seeds.',
            'Both extended arms use fresh A initialization and their exact corresponding TRAIN objective; only the iteration/evaluation caps change.',
            'TRAIN objective improvement does not imply development improvement or solver convergence.',
            'Own-budget effects and the matched data contrast are separate diagnostics; all six terminal models are retained.',
            'Earlier failures, O partial46/48 admission and original A operating points remain unchanged.'],total_seconds=time.monotonic()-started)
    write(HERE/'readout.json',result)
    write(HERE/'decision.json',dict(status='paired_solver_budget_diagnostic_complete',completed_utc=result['completed_utc'],
        per_seed={key:value['decision'] for key,value in results.items()},**aggregate,
        prior_failures_preserved=True,readout_sha256=r.sha256(HERE/'readout.json')))


def check_saved_control():
    baseline=r.READ(Z_FOLDER/'readout.json');original=json.dumps(baseline,sort_keys=True);results={};matched={}
    for key,value in baseline['seeds'].items():
        cohorts=copy.deepcopy(value['cohorts'])
        for c in cohorts.values():
            for row in c['rows']:
                for arm in ARMS:row['models'][arm]=copy.deepcopy(row['models'][arm[:1]])
        dec,raw=decision(cohorts);results[key]=dict(decision=dec);matched[key]=raw
        assert raw==value['decision']
        for arm in ARMS:
            original_guard=Z.Y.decide(cohorts) if arm=='Y2000' else value['decision']
            for field in ['global_guards_passed','U_known_retention_passed','U_outside_retention_passed']:
                assert dec['arm_guards'][arm][field]==original_guard[field]
            assert all(all(x==0 for x in c['delta'].values()) for c in dec['own_budget_changes'][arm]['cohorts'].values())
        for name,c in cohorts.items():
            s=summary(c['rows']);assert 'Y2000' in s['summaries']['all'] and 'Z2000' in s['summaries']['all']
            assert all(row['models'][a]==old['models'][a] for row,old in zip(c['rows'],value['cohorts'][name]['rows']) for a in old['models'])
    aggregate=aggregate_decisions(results,matched)
    assert aggregate['matched_data_contrast']==relabel(baseline['aggregate_decision'],{'Y':'Y2000','Z':'Z2000'})
    assert json.dumps(baseline,sort_keys=True)==original
    print(json.dumps(dict(status='saved_Y_Z_as_extended_control_passed',seeds=[42,43,44],
        inherited_U_guards_exact=True,own_budget_changes_zero=True,matched_Z_decision_exact=True,
        cached_models_unchanged=True,new_model_loads=0,new_model_forwards=0)))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);action=parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--prepare-plan',action='store_true');action.add_argument('--execute',action='store_true')
    action.add_argument('--check-saved-control',action='store_true');args=parser.parse_args()
    if args.prepare_plan:prepare_plan()
    elif args.check_saved_control:check_saved_control()
    else:
        torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
        with torch.inference_mode(),torch.backends.nnpack.flags(enabled=False):main()
