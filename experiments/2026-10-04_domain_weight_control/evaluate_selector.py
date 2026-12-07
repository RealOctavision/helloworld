"""AF cached-only selector readout: no encoder, classifier, capture, or calibration."""
from datetime import datetime,timezone
from pathlib import Path
import argparse,copy,importlib.util,json,time
import numpy as np
import torch

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
AE_DIR=HERE.parent/'2026-10-04_domain_coverage';AD_DIR=HERE.parent/'2026-10-04_domain_selector'
spec=importlib.util.spec_from_file_location('AF_immutable_AE_evaluator',AE_DIR/'evaluate_selector.py')
AE=importlib.util.module_from_spec(spec);spec.loader.exec_module(AE)
AD=AE.AD;r=AE.r;write=AE.write;relative=AE.relative
SEEDS=[42,43,44];REFS=AE.REFS;NEW=AE.NEW;ARMS=['B','U','AD','AF','AE']
RUNTIME=dict(device='cpu',feature_storage_dtype='float32',gate_dtype='float64',threads=1,
    interop_threads=1,deterministic=True,nnpack=False,encoder_forwards=0)
R_IDS=['R_development_google-www_document_only_2:main_document:37',
    'R_development_spotify_fullpage_2:main_document:96','R_development_spotify_document_only_3:main_document:93']


def prepare_plan():
    design_path=HERE/('design.json' if (HERE/'design.json').exists() else 'design.draft.json')
    design=r.READ(design_path);ae_plan=r.READ(AE_DIR/'evaluation_plan.json');saved=r.READ(AE_DIR/'readout.json')
    paths=dict(design=relative(design_path),evaluator=relative(Path(__file__)),AE_evaluator=relative(AE_DIR/'evaluate_selector.py'),
        AE_plan=relative(AE_DIR/'evaluation_plan.json'),AE_readout=relative(AE_DIR/'readout.json'),AE_residual=relative(AE_DIR/'residual_diagnosis.json'),
        AD_readiness=relative(AD_DIR/'readiness.json'),fitter=relative(HERE/'fit_gate.py'),fit_plan=relative(HERE/'training_plan.json'),
        fit_summary=relative(HERE/'runs/summary.json'),protocol=ae_plan['paths']['protocol'])
    sources=copy.deepcopy(ae_plan['sources_sha256']);sources.update(design['sources_sha256']);pending=[]
    def pin(path):
        path=ROOT/path
        if path.exists():sources[relative(path)]=r.sha256(path)
        else:pending.append(relative(path))
    for path in paths.values():pin(path)
    per_seed={}
    for seed in SEEDS:
        key=str(seed);per_seed[key]=dict(gate=relative(HERE/f'runs/seed{seed}/gate.pt'),result=relative(HERE/f'runs/seed{seed}/result.json'))
        for path in per_seed[key].values():pin(path)
    cohorts=copy.deepcopy(ae_plan['cohorts'])
    for name,entry in cohorts.items():
        entry['feature_cache_records']={}
        for seed in SEEDS:
            key=str(seed)
            record=next(v for v in saved['inference'] if v['seed']==seed and v['cohort']==name) if name==NEW else entry['A_cache_records'][key]
            assert r.sha256(ROOT/record['path'])==record['sha256'];pin(record['path'])
            entry['feature_cache_records'][key]=copy.deepcopy(record)
    if (ROOT/paths['fit_plan']).exists():
        for path,digest in r.READ(ROOT/paths['fit_plan'])['sources_sha256'].items():
            if path in sources:assert sources[path]==digest,path
            sources[path]=digest
    assert len(cohorts)==10 and sum(v['n'] for v in cohorts.values())==1263
    plan=dict(status='draft_pending_artifacts' if pending else 'draft_ready_for_evaluation_registration',
        created_utc=datetime.now(timezone.utc).isoformat(),stage=design['stage'],design_basis_sha256=r.sha256(design_path),
        seeds=SEEDS,paths=paths,per_seed=per_seed,cohorts=cohorts,sources_sha256=sources,pending_paths=sorted(set(pending)),
        runtime=RUNTIME,output_dir='runs/evaluation',cached_feature_rows=3789,cached_rows_per_seed=1263,new_gate_row_evaluations=3789,
        new_encoder_forwards=0,new_head_forwards=0,new_captures=0,new_fits=0,new_calibrations=0,
        inference_performed_before_registration=False,cost_measurement_performed=False,final_test_opened=False,policy_adopted=False,
        interpretation='All ten cohorts including former AE prospective sessions are now observed adaptive development diagnostics. Compare AD→AF on old TRAIN inputs and AF→AE at matched role/service-mode mass; do not treat seed repetitions as independent sessions.')
    assert not (HERE/plan['output_dir']).exists()
    write(HERE/'evaluation_plan.draft.json',plan)
    print(json.dumps(dict(status=plan['status'],pending=plan['pending_paths'],evaluator_sha256=r.sha256(Path(__file__)),draft_sha256=r.sha256(HERE/'evaluation_plan.draft.json'))))


def verify_plan(plan):
    assert plan['status']=='registered_before_model_readout' and not plan['pending_paths']
    assert plan['seeds']==SEEDS and plan['runtime']==RUNTIME and not plan['inference_performed_before_registration']
    for path,digest in plan['sources_sha256'].items():assert r.sha256(ROOT/path)==digest,path
    assert (ROOT/plan['paths']['evaluator']).resolve()==Path(__file__).resolve()
    design=r.READ(ROOT/plan['paths']['design']);summary=r.READ(ROOT/plan['paths']['fit_summary'])
    assert design['status'].startswith('registered_') and design['stage']==plan['stage']
    assert r.sha256(ROOT/plan['paths']['design'])==plan['design_basis_sha256']
    assert summary['status']=='all_three_TRAIN_gates_terminal' and summary['new_gate_fits']==3
    assert summary['development_forward_rows']==0 and set(summary['seeds'])=={'42','43','44'}
    assert datetime.fromisoformat(summary['completed_utc'])<=datetime.fromisoformat(plan['registered_utc'])
    for seed in SEEDS:
        key=str(seed);result=r.READ(ROOT/plan['per_seed'][key]['result'])
        assert result['status']=='terminal_gate_recorded' and result['finite_state']
        assert result['gate_sha256']==summary['seeds'][key]['gate_sha256']==r.sha256(ROOT/plan['per_seed'][key]['gate'])
        for field,path in [('plan_sha256','fit_plan'),('fitter_sha256','fitter'),('design_sha256','design')]:
            assert result['identity'][field]==r.sha256(ROOT/plan['paths'][path])
    return design


def load_caches(plan):
    saved=r.READ(ROOT/plan['paths']['AE_readout']);previous_plan=r.READ(ROOT/plan['paths']['AE_plan'])
    assert saved['status']=='domain_coverage_development_readout_complete'
    assert saved['evaluation_plan_sha256']==r.sha256(ROOT/plan['paths']['AE_plan'])
    output={}
    for name,entry in plan['cohorts'].items():
        prior=previous_plan['cohorts'][name]
        for field in ['input_path','input_sha256','ids','labels','indices','n','batch','raw500_array_sha256','normalized_array_sha256','input_transform']:
            assert entry[field]==prior[field],(name,field)
        assert r.sha256(ROOT/entry['input_path'])==entry['input_sha256']
        by_seed={}
        for seed in SEEDS:
            key=str(seed);sd=saved['seeds'][key];rows=sd['cohorts'][name]['rows'];record=entry['feature_cache_records'][key]
            expected=next(v for v in saved['inference'] if v['seed']==seed and v['cohort']==name) if name==NEW else prior['A_cache_records'][key]
            assert record==expected and record['batch']==entry['batch'] and record['n']==entry['n']
            assert r.sha256(ROOT/record['path'])==record['sha256']
            cache=AE.calibration.load_npz(ROOT/record['path'])
            assert [row['id'] for row in rows]==entry['ids'] and [row['y'] for row in rows]==entry['labels']
            assert np.array_equal(cache['id'],entry['ids']) and np.array_equal(cache['y'],entry['labels'])
            assert str(cache['source_inputs_sha256'])==entry['input_sha256']
            assert str(cache['raw500_array_sha256'])==entry['raw500_array_sha256']
            assert str(cache['normalized_array_sha256'])==entry['normalized_array_sha256']
            assert str(cache['A_state_sha256'])==sd['model_identity']['A']
            features=cache['features'];assert features.dtype==np.float32 and features.shape==(entry['n'],448) and np.isfinite(features).all()
            for row in rows:
                for arm in ['AD','AE']:
                    assert row['models'][arm]==row['models'][row['routes'][arm]['expert']]
                for model in row['models'].values():
                    assert model['accepted']==(model['prediction_index']>=0)==(model['entropy_score']>=sd['operating_point']['accept_threshold'])
            by_seed[key]=dict(features=features,rows=copy.deepcopy(rows))
        output[name]=by_seed
    assert len(output)==10 and sum(len(v['42']['rows']) for v in output.values())==1263
    return output,saved


def load_gate(plan,seed,saved):
    key=str(seed);result=r.READ(ROOT/plan['per_seed'][key]['result'])
    gate=torch.load(ROOT/plan['per_seed'][key]['gate'],map_location='cpu',weights_only=True)
    assert gate['identity']==result['identity'] and gate['seed']==seed and gate['threshold']==.5
    assert gate['feature_extractor_state_sha256']==saved['seeds'][key]['model_identity']['A']
    ae_plan=r.READ(ROOT/plan['paths']['AE_plan']);ae_design=r.READ(ROOT/ae_plan['paths']['design'])
    assert gate['A_checkpoint_sha256']==ae_design['frozen_experts_and_operating_points'][key]['A_encoder']['checkpoint_sha256']
    for field,shape in [('weight',(448,)),('bias',()),('mu',(448,)),('std',(448,))]:
        assert gate[field].dtype==torch.float64 and tuple(gate[field].shape)==shape and torch.isfinite(gate[field]).all()
    assert (gate['std']>0).all()
    return gate


def summarize(rows,policy,expected_native):
    groups=dict(all=rows,known=[row for row in rows if row['y']>=0],outside=[row for row in rows if row['y']<0])
    for field in ['service','mode','client_profile']:
        for value in sorted({row[field] for row in rows if field in row}):groups[field+'='+value]=[row for row in rows if row.get(field)==value]
    for field in ['mode','client_profile']:
        for service,value in sorted({(row['service'],row[field]) for row in rows if field in row and 'service' in row}):
            groups[service+'/'+field+'='+value]=[row for row in rows if row.get('service')==service and row.get(field)==value]
    out=dict(summaries={},paired={},domain_route={})
    for group,selected in groups.items():
        out['summaries'][group]={arm:AD.AC.count(selected,arm) for arm in ARMS}
        out['paired'][group]={before+'_to_'+after:AD.paired_generic(selected,before,after,policy['accept_threshold'])
            for before,after in [('AD','AF'),('AF','AE'),('U','AF'),('B','AF')]}
        out['domain_route'][group]={}
        for arm in ['AD','AF','AE']:
            nU=sum(row['routes'][arm]['expert']=='U' for row in selected)
            out['domain_route'][group][arm]=dict(n=len(selected),route_U=nU,route_B=len(selected)-nU,
                expected_native_domain=expected_native,domain_correct=nU if expected_native else len(selected)-nU,
                unique_capture_sessions=len({row.get('capture_id',row['id']) for row in selected}))
    return out


def decide(cohorts,complete):
    # Isolate the AF counts for the unchanged AE guard definitions; keep real AE outputs intact.
    isolated={name:dict(summaries={'all':copy.deepcopy(value['summaries']['all'])}) for name,value in cohorts.items()}
    for value in isolated.values():value['summaries']['all']['AE']=copy.deepcopy(value['summaries']['all']['AF'])
    decision=AE.decide(isolated,complete);decision['evaluated_arm']='AF'
    for name in cohorts:
        group=decision['source_B_protection' if name in REFS else 'native_U_retention'][name]
        assert group['after']==cohorts[name]['summaries']['all']['AF']
    return decision


def execute(plan_path):
    started=time.perf_counter();plan_path=Path(plan_path).resolve();plan=r.READ(plan_path);design=verify_plan(plan)
    AD.configure_runtime();caches,saved=load_caches(plan)
    output=HERE/plan['output_dir'];output.parent.mkdir(parents=True,exist_ok=True);output.mkdir(exist_ok=False)
    frozen=dict(frozen_utc=datetime.now(timezone.utc).isoformat(),evaluation_plan_sha256=r.sha256(plan_path),sources_sha256=plan['sources_sha256'],
        gate_sha256={str(s):r.sha256(ROOT/plan['per_seed'][str(s)]['gate']) for s in SEEDS},before_any_gate_load=True,new_encoder_forwards=0)
    write(output/'frozen_evaluation_identity.json',frozen);frozen_sha=r.sha256(output/'frozen_evaluation_identity.json')
    results={};gate_evaluation=[];ready=r.READ(ROOT/plan['paths']['AD_readiness'])
    with torch.inference_mode():
        for seed in SEEDS:
            key=str(seed);gate=load_gate(plan,seed,saved);policy=saved['seeds'][key]['operating_point'];cohorts={}
            for name,entry in plan['cohorts'].items():
                data=caches[name][key];rows=copy.deepcopy(data['rows']);features=torch.from_numpy(data['features'])
                logits,route=AE.apply_gate(rows,features,gate,'AF')
                for row,prior in zip(rows,data['rows']):
                    assert all(row['models'][arm]==prior['models'][arm] for arm in ['B','U','AD','AE'])
                    assert all(row['routes'][arm]==prior['routes'][arm] for arm in ['AD','AE'])
                path=output/f'seed{seed}_{name}_gate.npz'
                np.savez_compressed(path,id=np.asarray(entry['ids']),y=np.asarray(entry['labels']),gate_logit=logits.numpy(),route_U=route.numpy(),
                    feature_cache_sha256=np.asarray(entry['feature_cache_records'][key]['sha256']),gate_sha256=np.asarray(r.sha256(ROOT/plan['per_seed'][key]['gate'])))
                gate_evaluation.append(dict(seed=seed,cohort=name,n=len(rows),feature_cache=entry['feature_cache_records'][key],path=relative(path),sha256=r.sha256(path),new_encoder_forwards=0,new_head_forwards=0))
                cohorts[name]=dict(rows=rows,**summarize(rows,policy,name not in REFS))
            nonoverlap={}
            for name in REFS:
                check=ready['overlap_summary'][key][name]
                excluded={row['development_id'] for field in ['identity','capture_session','raw500','normalized'] for row in check[field]}
                selected=[row for row in cohorts[name]['rows'] if row['id'] not in excluded]
                nonoverlap[name]=dict(original_n=512,excluded_n=len(excluded),excluded_ids=sorted(excluded),descriptive_only=True,
                    full_cohort_criteria_unchanged=True,**summarize(selected,policy,False))
            r_rows=[copy.deepcopy(row) for row in cohorts['R_known']['rows'] if row['id'] in R_IDS];assert len(r_rows)==3
            results[key]=dict(cohorts=cohorts,strict_nonoverlap_source=nonoverlap,R_three_previous_losses=r_rows,
                decision=decide(cohorts,saved['prospective_cohort']['full_cohort_complete']),operating_point=policy,
                model_identity=saved['seeds'][key]['model_identity'],gate_sha256=r.sha256(ROOT/plan['per_seed'][key]['gate']),
                B_U_AD_AE_predictions_and_AD_AE_routes_unchanged=True)
            print(json.dumps(dict(seed=seed,decision=results[key]['decision'])),flush=True)
    assert len(gate_evaluation)==30 and sum(v['n'] for v in gate_evaluation)==3789
    for path,digest in plan['sources_sha256'].items():assert r.sha256(ROOT/path)==digest,path
    assert r.sha256(output/'frozen_evaluation_identity.json')==frozen_sha
    keys=['source_strict_passed','source_historical_passed','existing_native_passed','prospective_partial_retention_passed',
        'prospective_full_cohort_complete','all_admitted_checks_passed','all_declared_full_cohort_checks_passed']
    aggregate={k:all(v['decision'][k] for v in results.values()) for k in keys}
    readout=dict(status='domain_weight_control_cached_readout_complete',completed_utc=datetime.now(timezone.utc).isoformat(),seeds=results,aggregate_decision=aggregate,
        gate_evaluation=gate_evaluation,reused_A_feature_rows=3789,scored_rows_per_seed=1263,scored_rows_total=3789,
        evaluation_plan_sha256=r.sha256(plan_path),frozen_evaluation_identity_sha256=frozen_sha,sources_sha256=plan['sources_sha256'],sources_unchanged_at_end=True,
        cached_B_U_AD_AE_predictions_unchanged=True,AC_partial=saved['AC_partial'],AE_previous_prospective_cohort=saved['prospective_cohort'],
        new_encoder_model_loads=0,new_encoder_forwards=0,new_head_forwards=0,new_gate_fits_in_this_evaluation=0,
        new_captures=0,new_calibrations=0,cost_measurement_performed=False,policy_adopted=False,final_test_opened=False,
        limitations=['All ten cohorts have already been observed, including AE23. This is a posthoc adaptive diagnostic, not independent validation.',
            'Three seed gates reuse the same sessions and do not multiply independent sample size.',
            'Full source guards include May58/512 and QUIC1/512 exact TRAIN-input overlaps perseed. The nonoverlap subset is descriptive only.',
            'AC21/24 and AE23/24 remain partial; missing sessions are never counted as model success or failure.',
            'AD→AF varies old-input weighting; AF→AE uses matched role/service-mode mass while changing within-cell support/weights and TRAIN standardization. No isolated representation-causality claim.',
            'AF latency was not measured. Existing AD timing does not measure the changed gate routing mixture.'],total_seconds=time.perf_counter()-started)
    write(HERE/'readout.json',readout);write(HERE/'decision.json',dict(status='domain_weight_control_cached_decision_complete',**aggregate,
        seeds={s:v['decision'] for s,v in results.items()},readout_sha256=r.sha256(HERE/'readout.json'),policy_adopted=False,final_test_opened=False))
    print(json.dumps(dict(status=readout['status'],aggregate=aggregate,readout_sha256=r.sha256(HERE/'readout.json'))))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--plan',type=Path,default=HERE/'evaluation_plan.json')
    mode=parser.add_mutually_exclusive_group(required=True);mode.add_argument('--prepare-plan',action='store_true');mode.add_argument('--execute',action='store_true')
    args=parser.parse_args();prepare_plan() if args.prepare_plan else execute(args.plan)
