"""Evaluate frozen Y heads with immutable X caches; no training or calibration."""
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
X_FOLDER = HERE.parent/'2026-10-04_matched_source_oe_coverage'
X_EVALUATOR = X_FOLDER/'evaluate_matched_source_head.py'
spec = importlib.util.spec_from_file_location('Y_immutable_X_evaluation', X_EVALUATOR)
X = importlib.util.module_from_spec(spec); spec.loader.exec_module(X)
r, calibration, prior, head = X.r, X.calibration, X.prior, X.head
write, relative, array_sha = X.write, X.relative, X.array_sha
COHORTS, EXPECTED, RUNTIME = X.COHORTS, X.EXPECTED, X.RUNTIME
SOURCE_COHORTS = ['202505', 'QUIC22_Week47']
CRITERIA = dict(
    inherited_global='Original B/G/I/L global guards, unchanged; no repeated S-to-U Instagram gain requirement.',
    U_known='No raw-correct or correct-accept loss and no wrong-accept increase versus U in existing native cohorts and O/R known services.',
    U_outside='No outside-accept increase versus U in any of the seven cohorts.',
    X_source_known='No source known correct-accept loss versus X in each of the six seed/cohort cells.',
    X_source_outside='No outside-accept increase versus X in each of the six cells, and strict decrease in their aggregate.',
    success='All per-seed conditions and aggregate strict source-outside decrease; no adoption or final test.')


def compare(rows, before):
    a, b = prior.count(rows, before), prior.count(rows, 'Y')
    return dict(before=a, after=b, delta={key:b[key]-a[key] for key in a},
                paired=prior.paired(rows, before, 'Y'))


def relabel_guard(value):
    if isinstance(value, dict):
        return {key.replace('_with_X', '_with_Y'):
            ('Y' if key in ['after','evaluated_arm'] and item == 'X' else relabel_guard(item))
            for key,item in value.items()}
    if isinstance(value, list): return [relabel_guard(item) for item in value]
    return value


def decide(cohorts):
    # The alias exists only in this detached guard input; real cached X/U stay intact.
    alias = {name:dict(rows=copy.deepcopy(value['rows'])) for name,value in cohorts.items()}
    for value in alias.values():
        for row in value['rows']: row['models']['X'] = copy.deepcopy(row['models']['Y'])
    base = X.decide(alias)
    inherited = relabel_guard(base['inherited_U_global_guards_with_X'])
    inherited['evaluated_arm'] = 'Y'
    inherited['interpretation'] = 'Original B/G/I/L global guards applied to Y; no prior U Instagram-gain or X-versus-U strict-gain condition.'
    for name,value in inherited['inherited_L_guards_with_Y']['source_preservation']['groups'].items():
        assert value['after'] == prior.count(cohorts[name]['rows'], 'Y')
    source = {}
    for name in SOURCE_COHORTS:
        value = compare(cohorts[name]['rows'], 'X')
        value['checks'] = dict(correct_accept_no_loss=value['delta']['correct_accepts'] >= 0,
                               outside_accept_no_increase=value['delta']['unknown_accepts'] <= 0)
        value['passed'] = all(value['checks'].values())
        source[name] = value
    known_passed = all(value['checks']['correct_accept_no_loss'] for value in source.values())
    outside_passed = all(value['checks']['outside_accept_no_increase'] for value in source.values())
    before = sum(value['before']['unknown_accepts'] for value in source.values())
    after = sum(value['after']['unknown_accepts'] for value in source.values())
    inherited_passed = base['global_guards_passed'] and base['U_known_retention_passed'] and base['U_outside_retention_passed']
    return dict(inherited_U_global_guards_with_Y=inherited,
        paired_U_known_retention=relabel_guard(base['paired_U_known_retention']),
        paired_U_outside=relabel_guard(base['paired_U_outside']),
        paired_X_source=dict(before='X',after='Y',groups=source,
            known_correct_accept_retained=known_passed,outside_no_increase=outside_passed),
        source_outside=dict(before=before,after=after,delta=after-before,n=512,
            strict_decrease_required_at_aggregate_across_six_cells=True),
        global_guards_passed=base['global_guards_passed'],
        U_known_retention_passed=base['U_known_retention_passed'],
        U_outside_retention_passed=base['U_outside_retention_passed'],
        X_source_known_retention_passed=known_passed,X_source_outside_retention_passed=outside_passed,
        passed=inherited_passed and known_passed and outside_passed)


def aggregate_decisions(results):
    fields=['global_guards_passed','U_known_retention_passed','U_outside_retention_passed',
            'X_source_known_retention_passed','X_source_outside_retention_passed']
    aggregate={field:all(value['decision'][field] for value in results.values()) for field in fields}
    before=sum(value['decision']['source_outside']['before'] for value in results.values())
    after=sum(value['decision']['source_outside']['after'] for value in results.values())
    aggregate.update(source_outside_before_X=before,source_outside_after_Y=after,
        source_outside_delta=after-before,source_outside_n=1536,source_outside_strict_decrease=after<before,
        diagnostic_success=all(value['decision']['passed'] for value in results.values()) and after<before,
        all_seeds_required=True,policy_adopted=False,final_test_opened=False)
    return aggregate


def summary(rows):
    value=X.summary(rows)
    for group,counts in value['summaries'].items():
        if group=='all': selected=rows
        elif group=='known': selected=[row for row in rows if row['y']>=0]
        elif group=='outside': selected=[row for row in rows if row['y']<0]
        else:
            field,key=group.split('=',1); selected=[row for row in rows if row.get(field)==key]
        value['paired'][group].update({arm+'_to_Y':prior.paired(selected,arm,'Y')
            for arm in ['B','B_source_continuation','L','S','U','X'] if arm in counts})
    return value


def kind_descriptors(outputs, metadata):
    result=X.kind_descriptors(outputs,metadata)
    for name,values in metadata.items():
        for kind in ['background','named']:
            rows=[row for row,meta in zip(outputs[name]['rows'],values) if meta['kind']==kind]
            result[name][kind]['counts']['Y']=prior.count(rows,'Y')
            result[name][kind]['paired_U_to_Y']=prior.paired(rows,'U','Y')
            result[name][kind]['paired_X_to_Y']=prior.paired(rows,'X','Y')
    return result


def prepare_plan():
    x_plan=r.READ(X_FOLDER/'evaluation_plan.json'); baseline=r.READ(X_FOLDER/'readout.json')
    if (HERE/'design.json').exists():
        assert r.READ(HERE/'design.json')['evaluation_criteria']==CRITERIA
    paths=dict(x_plan['paths'])
    paths.update(design=relative(HERE/'design.json'),evaluator=relative(Path(__file__)),
        fitter=relative(HERE/'train_historical_head.py'),fit_plan=relative(HERE/'training_plan.json'),
        fit_summary=relative(HERE/'runs/summary.json'),X_evaluator=relative(X_EVALUATOR),
        X_readout=relative(X_FOLDER/'readout.json'),X_evaluation_plan=relative(X_FOLDER/'evaluation_plan.json'),
        X_fit_plan=relative(X_FOLDER/'training_plan.json'),X_fit_summary=relative(X_FOLDER/'runs/summary.json'),
        admission=relative(HERE/'admission.json'),train_manifest=relative(HERE/'admitted_data/input_manifest.json'),
        train_inputs=relative(HERE/'admitted_data/inputs.npz'))
    cohorts=copy.deepcopy(x_plan['cohorts']); files=set(paths.values()); per_seed={}
    for name,entry in cohorts.items():
        entry.pop('U_cache_records')
        entry['X_cache_records']=[copy.deepcopy(v) for v in baseline['inference'] if v['cohort']==name]
        assert entry['n']==EXPECTED[name] and len(entry['X_cache_records'])==3
        files.add(entry['input_path']);files.update(v['path'] for v in entry['X_cache_records'])
    for seed in [42,43,44]:
        folder=HERE/f'runs/seed{seed}'
        per_seed[str(seed)]={field:relative(folder/name) for field,name in [
            ('head','terminal_head.pt'),('summary','summary.json'),('register','fit_register.json'),
            ('result','result.json'),('feature_receipt','feature_receipt.json'),('features','features.npz'),
            ('input_manifest','input_manifest.json'),('targets','source_targets.npz')]}
        files.update(per_seed[str(seed)].values())
    for module in list(sys.modules.values())+[X]:
        filename=getattr(module,'__file__',None)
        if filename:
            path=Path(filename).resolve()
            if path.is_file() and path.suffix=='.py' and path.is_relative_to(ROOT) and '.venv' not in path.parts:
                files.add(relative(path))
    sources=dict(x_plan['sources_sha256'])
    if (HERE/'training_plan.json').exists():
        for path,digest in r.READ(HERE/'training_plan.json')['sources_sha256'].items():
            assert path not in sources or sources[path]==digest; sources[path]=digest
    pending=[]
    for path in sorted(files):
        if (ROOT/path).is_file():
            digest=r.sha256(ROOT/path);assert path not in sources or sources[path]==digest;sources[path]=digest
        else:pending.append(path)
    plan=dict(status='draft_pending_all_terminal_fits' if pending else 'draft_ready_for_evaluation_registration',
        created_utc=datetime.now(timezone.utc).isoformat(),seeds=[42,43,44],arm='Y',output_dir='runs/evaluation',
        paths=paths,cohorts=cohorts,per_seed=per_seed,evaluation_criteria=CRITERIA,sources_sha256=sources,
        pending_paths=pending,runtime=RUNTIME,inference_performed_before_registration=False,
        new_fits=0,new_calibrations=0,expected_cohort_forwards=21,expected_forward_batches=498,
        expected_rows_per_seed=1174,expected_total_rows=3522,baseline_forwards_repeated=False,
        final_test_opened=False,policy_adopted=False,
        registration_instructions='Refresh after final design and all three Y terminal fits; root reviews and registers evaluation_plan.json before one execution.')
    write(HERE/'evaluation_plan.draft.json',plan)
    print(json.dumps(dict(status=plan['status'],pending_paths=pending,evaluator_sha256=r.sha256(Path(__file__)))))


def main():
    started=time.monotonic();plan_path=HERE/'evaluation_plan.json';plan=r.READ(plan_path)
    assert plan['status']=='registered_before_model_readout' and not plan['pending_paths']
    assert plan['arm']=='Y' and plan['seeds']==[42,43,44] and plan['runtime']==RUNTIME
    assert plan['evaluation_criteria']==CRITERIA and not plan['inference_performed_before_registration']
    sources=plan['sources_sha256'];paths={key:ROOT/value for key,value in plan['paths'].items()}
    def verify(path,expected=None):
        digest=r.sha256(path)
        assert sources[relative(path)]==digest and (expected is None or expected==digest),path
        return digest
    for path in sources:verify(ROOT/path)
    assert paths['evaluator'].resolve()==Path(__file__).resolve()
    design,fit_plan,fit_summary,protocol,baseline,x_plan,x_fit=[r.READ(paths[key]) for key in
        ['design','fit_plan','fit_summary','protocol','X_readout','X_evaluation_plan','X_fit_summary']]
    assert design['status']=='registered_after_admission_before_features_or_training' and fit_plan['status']=='registered_before_training'
    assert design['evaluation_criteria']==plan['evaluation_criteria']==CRITERIA
    assert fit_summary['status']=='training_only_solves_terminal' and set(fit_summary['seeds'])=={'42','43','44'}
    assert fit_summary['plan_sha256']==verify(paths['fit_plan']) and fit_summary['fitter_sha256']==verify(paths['fitter'])
    hist=design['selection']['planned_historical_rows'];jan=design['selection']['planned_January_rows']
    assert hist+jan==10000 and fit_summary['new_head_fits']==3
    assert fit_summary['new_feature_forward_rows']==3*hist and fit_summary['new_feature_forward_batches']==3*((hist+63)//64)
    assert fit_summary['development_forward_rows']==fit_summary['calibration_fits']==0
    assert fit_summary['new_target_forwards']==fit_summary['new_captures']==0
    assert fit_summary['APP_count_and_weight_preserved'] and fit_summary['unchanged_X_roles']==[0,1,3]
    assert datetime.fromisoformat(fit_summary['completed_utc'])<=datetime.fromisoformat(plan['registered_utc'])<=datetime.now(timezone.utc)
    assert not baseline['aggregate_decision']['diagnostic_success'] and not baseline['policy_adopted'] and not baseline['final_test_opened']
    assert fit_plan['optimizer']==r.READ(paths['X_fit_plan'])['optimizer']
    assert fit_plan['consistency']==dict(temperature=2.,coefficient=.5,source_known_draw_denominator=100000,outside_anchor=False)
    assert fit_plan['role_weights']==[.75,.25,.075,.025]
    classes=protocol['class_order'];r.runner.legacy.CLASSES=classes;head.expanded.teacher_lab.legacy.CLASSES=classes
    cohorts={};cache_identity=[]
    for name,entry in plan['cohorts'].items():
        for field in ['input_path','input_sha256','indices','ids','labels','n','raw500_array_sha256','batch']:
            assert entry[field]==x_plan['cohorts'][name][field]
        data=calibration.load_npz(ROOT/entry['input_path']);verify(ROOT/entry['input_path'],entry['input_sha256'])
        raw=r.cropped(data['X'],500) if name in SOURCE_COHORTS else data['X'][entry['indices']]
        assert raw.dtype==np.int32 and raw.shape==(EXPECTED[name],3,30) and array_sha(raw)==entry['raw500_array_sha256']
        assert np.array_equal(data['y'][entry['indices']],entry['labels'])
        seed_rows={key:copy.deepcopy(value['cohorts'][name]['rows']) for key,value in baseline['seeds'].items()}
        for key,rows in seed_rows.items():
            assert [row['id'] for row in rows]==entry['ids'] and [row['y'] for row in rows]==entry['labels']
            assert all(row['split']==('source_reference' if name in SOURCE_COHORTS else 'development') for row in rows)
            assert all('U' in row['models'] and 'X' in row['models'] and 'Y' not in row['models'] for row in rows)
        for record in entry['X_cache_records']:
            assert record in baseline['inference'] and record['arm']=='X' and record['cohort']==name and record['batch']==entry['batch']
            verify(ROOT/record['path'],record['sha256']);cache=calibration.load_npz(ROOT/record['path'])
            assert np.array_equal(cache['id'],entry['ids']) and np.array_equal(cache['y'],entry['labels'])
            assert np.array_equal(cache['selected_indices'],entry['indices'])
            assert str(cache['source_inputs_sha256'])==entry['input_sha256'] and str(cache['raw500_array_sha256'])==entry['raw500_array_sha256']
            key=str(record['seed']);replay=copy.deepcopy(seed_rows[key]);policy=protocol['seeds'][key]['calibration']
            assert policy==baseline['seeds'][key]['operating_point']
            calibration.score_rows(replay,'X_replay',torch.from_numpy(cache['logits']),policy['temperature'],policy['accept_threshold'],classes)
            assert all(a['models']['X']==b['models']['X_replay'] for a,b in zip(seed_rows[key],replay))
            cache_identity.append(dict(seed=record['seed'],cohort=name,n=len(replay),
                X_cached_ID_label_policy_predictions_exact=True,new_model_forwards=0))
        cohorts[name]=dict(X=torch.from_numpy(r.runner.clip(raw)),rows=seed_rows,entry=entry)
    assert set(cohorts)==set(COHORTS) and len(cache_identity)==21 and sum(len(c['X']) for c in cohorts.values())==1174
    kind_metadata=X.outside_kind_metadata(plan,verify)
    output=HERE/plan['output_dir'];output.parent.mkdir(parents=True,exist_ok=True);output.mkdir(exist_ok=False)
    identity_path=output/'frozen_evaluation_identity.json'
    write(identity_path,dict(frozen_utc=datetime.now(timezone.utc).isoformat(),evaluation_plan_sha256=r.sha256(plan_path),
        design_sha256=verify(paths['design']),fit_summary_sha256=verify(paths['fit_summary']),
        X_readout_sha256=verify(paths['X_readout']),evaluator_sha256=verify(Path(__file__)),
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
        assert fit['identity']['X_plan_sha256']==verify(paths['X_fit_plan']) and fit['identity']['X_summary_sha256']==verify(paths['X_fit_summary'])
        assert fit['identity']['X_terminal_head_sha256']==baseline['seeds'][key]['terminal_head_sha256']
        receipt=r.READ(ROOT/entry['feature_receipt']);verify(ROOT/entry['feature_receipt'],fit['identity']['feature_receipt_sha256'])
        assert receipt==fit['feature_receipt']==register['feature_receipt'] and receipt['extractor_state_unchanged']
        assert receipt['admission_sha256']==fit['identity']['admission_sha256']==verify(paths['admission'])
        assert receipt['admitted_inputs_sha256']==fit['identity']['admitted_inputs_sha256']==verify(paths['train_inputs'])
        assert receipt['new_feature_forward_rows']==hist and receipt['new_feature_forward_batches']==(hist+63)//64
        assert receipt['new_target_forwards']==receipt['development_forward_rows']==receipt['calibration_fits']==0
        assert receipt['historical_rows']==hist and receipt['January_rows']==jan and receipt['source_OE_rows']==10000
        assert receipt['source_target_file_bytes_exact_U'] and set(receipt['unchanged_X_roles'])=={'0','1','3'}
        assert receipt['APP_count_and_weight_conserved'] and receipt['maximum_APP_weight_error']<=1e-9
        assert receipt['APP_count']==len(receipt['per_APP'])==33 and receipt['shape']==[110070,448]
        for app,value in receipt['per_APP'].items():
            quota=design['selection']['quotas'][app]
            assert value['rows']==quota['total_rows'] and value['historical_rows']==quota['historical_rows'] and value['January_rows']==quota['January_rows']
            assert value['row_count_preserved'] and abs(value['U_weight']-value['X_weight'])<=1e-9 and abs(value['X_weight']-value['Y_weight'])<=1e-9
        assert abs(sum(value['Y_weight'] for value in receipt['per_APP'].values())-4800.)<=1e-9
        assert all(value['features_labels_weights_metadata_and_order_exact'] for value in receipt['unchanged_X_roles'].values())
        assert [receipt['unchanged_X_roles'][str(role)]['rows'] for role in [0,1,3]]==[100000,46,24]
        assert receipt['January_features_reused_exact'] and receipt['January_raw500_source_join_exact']
        assert receipt['historical_raw500_not_recropped'] and receipt['clip_applied_once_to_admitted_raw500']
        assert receipt['source_index_ID_file_row_APP_exact'] and receipt['all_rows_TRAIN']
        assert receipt['extractor_state_sha256']==x_fit['seeds'][key]['feature_receipt']['extractor_state_sha256']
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
            calibration.score_rows(rows,'Y',logits,policy['temperature'],policy['accept_threshold'],classes)
            assert all(all(row['models'][arm]==value for arm,value in old['models'].items()) for row,old in zip(rows,c['rows'][key]))
            path=output/f'seed{seed}_Y_{name}_logits.npz'
            np.savez_compressed(path,id=np.asarray(c['entry']['ids']),y=np.asarray(c['entry']['labels']),logits=logits.numpy(),
                selected_indices=np.asarray(c['entry']['indices']),source_inputs_sha256=np.asarray(c['entry']['input_sha256']),
                raw500_array_sha256=np.asarray(c['entry']['raw500_array_sha256']))
            inference.append(dict(seed=seed,arm='Y',cohort=name,n=len(rows),batch=batch,
                batches=(len(rows)+batch-1)//batch,path=relative(path),sha256=r.sha256(path)))
            outputs[name]=dict(rows=rows,**summary(rows))
        assert head.state_digest(model.state_dict())==before
        results[key]=dict(cohorts=outputs,decision=decide(outputs),operating_point=policy,
            Y_fit_stop=fit['stop'],outside_kind_descriptors=kind_descriptors(outputs,kind_metadata),terminal_head_sha256=fitted['terminal_head_sha256'],
            head_rounding_float64_to_float32=rounding,nonclassifier_exact_A=True,
            weights_and_buffers_unchanged=True,assembled_state_sha256=before)
        print(json.dumps(dict(seed=seed,global_guards_passed=results[key]['decision']['global_guards_passed'],
            passed=results[key]['decision']['passed'],source_outside=results[key]['decision']['source_outside'])),flush=True)
        del model,initial,terminal,assembled
    assert len(inference)==21 and sum(v['n'] for v in inference)==3522 and sum(v['batches'] for v in inference)==498
    assert r.sha256(identity_path)==identity_sha
    for path in sources:verify(ROOT/path)
    aggregate=aggregate_decisions(results)
    result=dict(status='matched_historical_OE_development_evaluation_complete',completed_utc=datetime.now(timezone.utc).isoformat(),
        seeds=results,aggregate_decision=aggregate,inference=inference,baseline_cache_identity=cache_identity,
        new_model_cohort_forwards=21,new_model_forward_batches=498,scored_rows_per_seed=1174,scored_rows_total=3522,
        new_fits=0,training_stage_head_fits=3,new_calibrations=0,new_capture_sessions=0,
        training_rows_scored_during_evaluation=0,baseline_forwards_repeated=False,original_A_policy_unchanged=True,
        prior_X_decision=baseline['aggregate_decision'],prior_K_L_M_P_S_U_X_failures_preserved=True,
        outside_kind_metadata=kind_metadata,outside_kind_descriptors_are_decision_free=True,
        O_admission=baseline['O_admission'],R_admission=baseline['R_admission'],
        evaluation_plan_sha256=r.sha256(plan_path),frozen_evaluation_identity_sha256=identity_sha,
        sources_sha256=sources,sources_unchanged_at_end=True,final_test_opened=False,policy_adopted=False,candidate_selected=False,
        limitations=['Repeated development readout; no fresh final-test claim.',
            'Historical within-APP inputs change with APP counts and masses fixed; not a pure time effect or globally unseen data.',
            'New X-source correct-accept no-loss protection is required independently of outside improvements.',
            'Earlier failures remain; O partial46/48 and shared three-seed sessions remain unchanged.'],total_seconds=time.monotonic()-started)
    write(HERE/'readout.json',result)
    write(HERE/'decision.json',dict(status='matched_historical_OE_diagnostic_complete',completed_utc=result['completed_utc'],
        per_seed={key:value['decision'] for key,value in results.items()},**aggregate,
        prior_K_L_M_P_S_U_X_failures_preserved=True,candidate_selected=False,readout_sha256=r.sha256(HERE/'readout.json')))


def check_saved_control():
    baseline=r.READ(X_FOLDER/'readout.json');before=json.dumps(baseline,sort_keys=True);results={}
    for seed,value in baseline['seeds'].items():
        cohorts=copy.deepcopy(value['cohorts'])
        for cohort in cohorts.values():
            for row in cohort['rows']:row['models']['Y']=copy.deepcopy(row['models']['X'])
        result=decide(cohorts);results[seed]=dict(decision=result)
        for field in ['global_guards_passed','U_known_retention_passed','U_outside_retention_passed']:
            assert result[field]==value['decision'][field]
        assert result['X_source_known_retention_passed'] and result['X_source_outside_retention_passed']
        assert result['source_outside']['delta']==0
        assert all(row['models']['Y']==row['models']['X'] for c in cohorts.values() for row in c['rows'])
    aggregate=aggregate_decisions(results)
    assert not aggregate['source_outside_strict_decrease'] and not aggregate['diagnostic_success']
    assert json.dumps(baseline,sort_keys=True)==before
    print(json.dumps(dict(status='saved_X_as_Y_control_passed',seeds=[42,43,44],
        inherited_and_U_guards_exact=True,X_source_no_loss_checks_passed=True,
        strict_source_gain_rejected=True,source_rows_unchanged=True,new_predictions=0,new_model_forwards=0)))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);action=parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--prepare-plan',action='store_true');action.add_argument('--execute',action='store_true')
    action.add_argument('--check-saved-control',action='store_true');args=parser.parse_args()
    if args.prepare_plan:prepare_plan()
    elif args.check_saved_control:check_saved_control()
    else:
        torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
        with torch.inference_mode(),torch.backends.nnpack.flags(enabled=False):main()
