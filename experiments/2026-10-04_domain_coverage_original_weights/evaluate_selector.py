"""AG cached-only readout of the fourth fixed coverage/weight condition."""
from datetime import datetime,timezone
from pathlib import Path
import argparse,copy,importlib.util,json,time
import numpy as np
import torch

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
AF_DIR=HERE.parent/'2026-10-04_domain_weight_control'
spec=importlib.util.spec_from_file_location('AG_immutable_AF_evaluator',AF_DIR/'evaluate_selector.py')
AF=importlib.util.module_from_spec(spec);spec.loader.exec_module(AF)
AE,AD,r=AF.AE,AF.AD,AF.r
write,relative=AF.write,AF.relative
SEEDS,REFS,NEW,RUNTIME=AF.SEEDS,AF.REFS,AF.NEW,AF.RUNTIME
ARMS=['B','U','AD','AF','AG','AE'];PAIRS=[('AD','AG'),('AF','AE'),('AG','AE'),('U','AG'),('B','AG')]


def prepare_plan():
    design_path=HERE/('design.json' if (HERE/'design.json').exists() else 'design.draft.json')
    design=r.READ(design_path);previous=r.READ(AF_DIR/'evaluation_plan.json');saved=r.READ(AF_DIR/'readout.json')
    paths=dict(previous['paths'],design=relative(design_path),evaluator=relative(Path(__file__)),AF_evaluator=relative(AF_DIR/'evaluate_selector.py'),
        AF_plan=relative(AF_DIR/'evaluation_plan.json'),AF_readout=relative(AF_DIR/'readout.json'),fitter=relative(HERE/'fit_gate.py'),
        fit_plan=relative(HERE/'training_plan.json'),fit_summary=relative(HERE/'runs/summary.json'))
    sources=copy.deepcopy(previous['sources_sha256']);sources.update(design['sources_sha256']);pending=[]
    def pin(path):
        path=ROOT/path
        if path.exists():sources[relative(path)]=r.sha256(path)
        else:pending.append(relative(path))
    for path in paths.values():pin(path)
    per_seed={}
    for seed in SEEDS:
        key=str(seed);per_seed[key]=dict(gate=relative(HERE/f'runs/seed{seed}/gate.pt'),result=relative(HERE/f'runs/seed{seed}/result.json'))
        for path in per_seed[key].values():pin(path)
    cohorts=copy.deepcopy(previous['cohorts'])
    for name,entry in cohorts.items():
        entry['AF_gate_cache_records']={}
        for seed in SEEDS:
            key=str(seed);record=next(v for v in saved['gate_evaluation'] if v['seed']==seed and v['cohort']==name)
            assert record['feature_cache']==entry['feature_cache_records'][key]
            for cache in [record,record['feature_cache']]:assert r.sha256(ROOT/cache['path'])==cache['sha256'];pin(cache['path'])
            entry['AF_gate_cache_records'][key]=copy.deepcopy(record)
    if (ROOT/paths['fit_plan']).exists():
        for path,digest in r.READ(ROOT/paths['fit_plan'])['sources_sha256'].items():
            if path in sources:assert sources[path]==digest,path
            sources[path]=digest
    assert len(cohorts)==10 and sum(v['n'] for v in cohorts.values())==1263
    plan=dict(status='draft_pending_artifacts' if pending else 'draft_ready_for_evaluation_registration',created_utc=datetime.now(timezone.utc).isoformat(),
        stage=design['stage'],design_basis_sha256=r.sha256(design_path),seeds=SEEDS,paths=paths,per_seed=per_seed,cohorts=cohorts,
        sources_sha256=sources,pending_paths=sorted(set(pending)),runtime=RUNTIME,output_dir='runs/evaluation',
        cached_feature_rows=3789,cached_rows_per_seed=1263,new_gate_row_evaluations=3789,
        new_encoder_forwards=0,new_head_forwards=0,new_captures=0,new_fits=0,new_calibrations=0,inference_performed_before_registration=False,
        cost_measurement_performed=False,final_test_opened=False,policy_adopted=False,
        primary_source_guard='Unchanged per-seed full-reference CA>=B and OA<=B; WA is reported separately and does not strengthen this criterion.',
        interpretation='All ten cohorts, including AE23, are already observed adaptive development diagnostics. Shared sessions across seeds are not independent validation. Finish AG only; no next experiment is part of this plan.')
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
        for field,path in [('plan_sha256','fit_plan'),('fitter_sha256','fitter'),('design_sha256','design')]:assert result['identity'][field]==r.sha256(ROOT/plan['paths'][path])
    return design


def load_caches(plan):
    # AF's existing loader verifies every feature file, original input identity and ordered ID/y.
    caches,ae_saved=AF.load_caches(plan);saved=r.READ(ROOT/plan['paths']['AF_readout'])
    previous_plan=r.READ(ROOT/plan['paths']['AF_plan'])
    assert saved['status']=='domain_weight_control_cached_readout_complete'
    assert saved['evaluation_plan_sha256']==r.sha256(ROOT/plan['paths']['AF_plan'])
    for name,entry in plan['cohorts'].items():
        assert entry['feature_cache_records']==previous_plan['cohorts'][name]['feature_cache_records']
        for seed in SEEDS:
            key=str(seed);sd=saved['seeds'][key];rows=sd['cohorts'][name]['rows'];prior=caches[name][key]['rows']
            assert sd['operating_point']==ae_saved['seeds'][key]['operating_point'] and sd['model_identity']==ae_saved['seeds'][key]['model_identity']
            assert [(row['id'],row['y']) for row in rows]==[(row['id'],row['y']) for row in prior]
            assert all(all(row['models'][arm]==old['models'][arm] for arm in ['B','U','AD','AE']) for row,old in zip(rows,prior))
            record=entry['AF_gate_cache_records'][key];assert record in saved['gate_evaluation'] and r.sha256(ROOT/record['path'])==record['sha256']
            gate_cache=AE.calibration.load_npz(ROOT/record['path'])
            assert np.array_equal(gate_cache['id'],entry['ids']) and np.array_equal(gate_cache['y'],entry['labels'])
            assert str(gate_cache['feature_cache_sha256'])==entry['feature_cache_records'][key]['sha256']
            assert str(gate_cache['gate_sha256'])==sd['gate_sha256']
            assert np.array_equal(gate_cache['gate_logit'],[row['routes']['AF']['logit'] for row in rows])
            assert np.array_equal(gate_cache['route_U'],[row['routes']['AF']['expert']=='U' for row in rows])
            assert all(row['models']['AF']==row['models'][row['routes']['AF']['expert']] for row in rows)
            caches[name][key]['rows']=copy.deepcopy(rows)
    return caches,saved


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
        out['paired'][group]={before+'_to_'+after:AD.paired_generic(selected,before,after,policy['accept_threshold']) for before,after in PAIRS}
        out['domain_route'][group]={}
        for arm in ['AD','AF','AG','AE']:
            nU=sum(row['routes'][arm]['expert']=='U' for row in selected)
            out['domain_route'][group][arm]=dict(n=len(selected),route_U=nU,route_B=len(selected)-nU,
                expected_native_domain=expected_native,domain_correct=nU if expected_native else len(selected)-nU,
                unique_capture_sessions=len({row.get('capture_id',row['id']) for row in selected}))
    return out


def decide(cohorts,complete):
    # Only a copied guard-input dictionary is aliased; real AF/AE models and results stay separate.
    isolated={name:dict(summaries={'all':copy.deepcopy(value['summaries']['all'])}) for name,value in cohorts.items()}
    for value in isolated.values():value['summaries']['all']['AF']=copy.deepcopy(value['summaries']['all']['AG'])
    decision=AF.decide(isolated,complete);decision['evaluated_arm']='AG'
    for name in cohorts:
        group=decision['source_B_protection' if name in REFS else 'native_U_retention'][name]
        assert group['after']==cohorts[name]['summaries']['all']['AG']
    return decision


def execute(plan_path):
    started=time.perf_counter();plan_path=Path(plan_path).resolve();plan=r.READ(plan_path);verify_plan(plan)
    AD.configure_runtime();caches,saved=load_caches(plan)
    output=HERE/plan['output_dir'];output.parent.mkdir(parents=True,exist_ok=True);output.mkdir(exist_ok=False)
    frozen=dict(frozen_utc=datetime.now(timezone.utc).isoformat(),evaluation_plan_sha256=r.sha256(plan_path),sources_sha256=plan['sources_sha256'],
        gate_sha256={str(s):r.sha256(ROOT/plan['per_seed'][str(s)]['gate']) for s in SEEDS},before_any_gate_load=True,new_encoder_forwards=0)
    write(output/'frozen_evaluation_identity.json',frozen);frozen_sha=r.sha256(output/'frozen_evaluation_identity.json')
    results={};gate_evaluation=[];ready=r.READ(ROOT/plan['paths']['AD_readiness'])
    with torch.inference_mode():
        for seed in SEEDS:
            key=str(seed);gate=AF.load_gate(plan,seed,saved);policy=saved['seeds'][key]['operating_point'];cohorts={}
            for name,entry in plan['cohorts'].items():
                data=caches[name][key];rows=copy.deepcopy(data['rows']);features=torch.from_numpy(data['features'])
                logits,route=AE.apply_gate(rows,features,gate,'AG')
                for row,prior in zip(rows,data['rows']):
                    assert all(row['models'][arm]==prior['models'][arm] for arm in ['B','U','AD','AF','AE'])
                    assert all(row['routes'][arm]==prior['routes'][arm] for arm in ['AD','AF','AE'])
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
            r_rows=[copy.deepcopy(row) for row in cohorts['R_known']['rows'] if row['id'] in AF.R_IDS];assert len(r_rows)==3
            results[key]=dict(cohorts=cohorts,strict_nonoverlap_source=nonoverlap,R_three_previous_losses=r_rows,
                decision=decide(cohorts,saved['AE_previous_prospective_cohort']['full_cohort_complete']),operating_point=policy,
                model_identity=saved['seeds'][key]['model_identity'],gate_sha256=r.sha256(ROOT/plan['per_seed'][key]['gate']),
                B_U_AD_AF_AE_predictions_and_routes_unchanged=True)
            print(json.dumps(dict(seed=seed,decision=results[key]['decision'])),flush=True)
    assert len(gate_evaluation)==30 and sum(v['n'] for v in gate_evaluation)==3789
    for path,digest in plan['sources_sha256'].items():assert r.sha256(ROOT/path)==digest,path
    assert r.sha256(output/'frozen_evaluation_identity.json')==frozen_sha
    keys=['source_strict_passed','source_historical_passed','existing_native_passed','prospective_partial_retention_passed',
        'prospective_full_cohort_complete','all_admitted_checks_passed','all_declared_full_cohort_checks_passed']
    aggregate={k:all(v['decision'][k] for v in results.values()) for k in keys}
    readout=dict(status='domain_coverage_original_weights_cached_readout_complete',completed_utc=datetime.now(timezone.utc).isoformat(),seeds=results,aggregate_decision=aggregate,
        gate_evaluation=gate_evaluation,reused_A_feature_rows=3789,scored_rows_per_seed=1263,scored_rows_total=3789,
        evaluation_plan_sha256=r.sha256(plan_path),frozen_evaluation_identity_sha256=frozen_sha,sources_sha256=plan['sources_sha256'],sources_unchanged_at_end=True,
        cached_B_U_AD_AF_AE_predictions_unchanged=True,AC_partial=saved['AC_partial'],AE_previous_prospective_cohort=saved['AE_previous_prospective_cohort'],
        new_encoder_model_loads=0,new_encoder_forwards=0,new_head_forwards=0,new_gate_fits_in_this_evaluation=0,
        new_captures=0,new_calibrations=0,cost_measurement_performed=False,policy_adopted=False,final_test_opened=False,
        limitations=['All ten cohorts have already been observed, including AE23. This is adaptive development analysis, not independent validation.',
            'Three seed gates share sessions. AC21/24 and AE23/24 remain partial; missing sessions are not model successes or failures.',
            'Source full512 guards retain May58 and QUIC1 exact TRAIN-input overlaps perseed. The nonoverlap subset is descriptive only.',
            'Primary source CA/OA protection does not guarantee known wrong-accept preservation; WA and paired changes are explicit separate diagnostics.',
            'Fixed cell-mass contrasts still change fitted standardization and/or within-cell support. No unqualified causal/generalization claim.',
            'No new latency benchmark was run. This bounded task finishes AG without scheduling or designing a further experiment.'],total_seconds=time.perf_counter()-started)
    write(HERE/'readout.json',readout);write(HERE/'decision.json',dict(status='domain_coverage_original_weights_cached_decision_complete',**aggregate,
        seeds={s:v['decision'] for s,v in results.items()},readout_sha256=r.sha256(HERE/'readout.json'),policy_adopted=False,final_test_opened=False))
    print(json.dumps(dict(status=readout['status'],aggregate=aggregate,readout_sha256=r.sha256(HERE/'readout.json'))))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--plan',type=Path,default=HERE/'evaluation_plan.json')
    mode=parser.add_mutually_exclusive_group(required=True);mode.add_argument('--prepare-plan',action='store_true');mode.add_argument('--execute',action='store_true')
    args=parser.parse_args();prepare_plan() if args.prepare_plan else execute(args.plan)
