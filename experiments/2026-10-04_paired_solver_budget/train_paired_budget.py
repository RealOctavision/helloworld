"""AA: fresh-A paired Y/Z head solves with one larger fixed LBFGS budget."""
from pathlib import Path
import argparse
import gc
import hashlib
import importlib.util
import inspect
import json
import sys
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
S_PATH=HERE.parent/'2026-10-04_native_known_coverage/train_coverage_head.py'
spec=importlib.util.spec_from_file_location('AA_immutable_S_solver',S_PATH)
S=importlib.util.module_from_spec(spec);spec.loader.exec_module(S)
base,original,arrays,objective=S.base,S.original,S.arrays,S.objective
REL=lambda p:str(Path(p).resolve().relative_to(ROOT))
HOMES={'Y2000':HERE.parent/'2026-10-04_matched_historical_oe','Z2000':HERE.parent/'2026-10-04_matched_historical_known'}
SETTINGS=dict(lr=1.,max_iter=2000,max_eval=4000,tolerance_grad=1e-6,tolerance_change=1e-10,history_size=20,line_search_fn='strong_wolfe')


def prefix_check(prior,current):
    strip=lambda row:{key:value for key,value in row.items() if key!='elapsed_seconds'}
    shared=min(len(prior),len(current));first=None
    for i in range(shared):
        a,b=strip(prior[i]),strip(current[i])
        if a!=b:
            first=dict(closure_evaluation=i+1,prior=a,current=b);break
    return dict(exact=first is None and shared==len(prior),prior_closure_count=len(prior),current_closure_count=len(current),
        compared_closure_count=shared,first_mismatch=first,excluded_fields=['elapsed_seconds'],
        compared_fields=sorted(strip(prior[0])),semantics='Compare every saved500 closure including line-search trials; no new control fit')


def cache_data(plan,arm,seed):
    arm_entry=plan['per_arm'][arm];entry=arm_entry['per_seed'][str(seed)]
    get=lambda key:ROOT/entry[key]
    prior_plan=base.READ(ROOT/arm_entry['prior_plan']);total=base.READ(ROOT/arm_entry['prior_summary'])
    saved=base.READ(get('summary'));receipt=base.READ(get('feature_receipt'));register=base.READ(get('register'));result=base.READ(get('result'))
    assert total['plan_sha256']==base.SHA(ROOT/arm_entry['prior_plan']) and total['fitter_sha256']==base.SHA(ROOT/arm_entry['prior_fitter'])
    assert saved==total['seeds'][str(seed)] and saved['status']=='terminal_iterate_recorded'
    assert base.SHA(get('register'))==saved['fit_register_sha256'] and register['identity']==saved['identity']
    assert receipt==saved['feature_receipt']==register['feature_receipt']
    assert base.SHA(get('feature_receipt'))==saved['identity']['feature_receipt_sha256'] and receipt['extractor_state_unchanged']
    assert base.SHA(get('features'))==receipt['feature_file_sha256'] and base.SHA(get('manifest'))==receipt['input_manifest_sha256']
    assert base.SHA(get('targets'))==receipt['source_targets_sha256']==saved['identity']['source_targets_sha256']
    assert base.SHA(get('result'))==saved['result_sha256'] and base.SHA(get('head'))==result['terminal_head_sha256']
    assert base.SHA(get('history'))==result['history_sha256']
    assert result['finite_state'] and result['failure'] is None and result['model_selection']=='Sole terminal LBFGS iterate'
    assert prior_plan['optimizer']==dict(SETTINGS,max_iter=500,max_eval=1000)==result['settings']
    assert prior_plan['role_weights']==S.ROLE_WEIGHTS and prior_plan['consistency']==S.CONSISTENCY
    assert entry['initial_model']==prior_plan['per_seed'][str(seed)]['initial_model'] and entry['config']==prior_plan['per_seed'][str(seed)]['config']
    data=arrays(get('features'));rows=base.READ(get('manifest'))['rows'];targets=arrays(get('targets'))
    for field,dtype,key in [('features','<f4','feature_array_sha256'),('y','<i8','labels_sha256'),('multiplicity','<f8','multiplicity_float64_sha256'),('group','<i8','group_sha256')]:assert base.ARRAY_SHA(data[field],dtype)==receipt[key]
    assert data['features'].shape==(110070,448) and data['features'].dtype==np.float32
    assert all(row['split']=='train' and row['group']==int(data['group'][i]) and row['y']==int(data['y'][i]) and row['multiplicity']==data['multiplicity'][i] for i,row in enumerate(rows))
    assert np.allclose([data['multiplicity'][data['group']==i].sum() for i in range(4)],[100000,1600,4800,1600],atol=1e-9,rtol=0)
    assert set(targets)=={'A_logits','target_logp'} and all(t.shape==(100000,20) and t.dtype==np.float64 and np.isfinite(t).all() for t in targets.values())
    initial=torch.load(ROOT/entry['initial_model']['checkpoint_path'],map_location='cpu',weights_only=True)
    assert base.state_digest(initial)==receipt['extractor_state_sha256'] and entry['initial_model']['checkpoint_sha256']==receipt['A_checkpoint_sha256']
    a_head={name:initial['backbone.classifier.'+name].double().clone() for name in ['weight','bias']};del initial
    prior_head=torch.load(get('head'),map_location='cpu',weights_only=True)
    assert all(v.dtype==torch.float64 and torch.isfinite(v).all() for v in prior_head.values())
    proof=dict(status='immutable_TRAIN_caches_reused',arm=arm,seed=seed,prior_arm=arm_entry['prior_arm'],
        paths={key:entry[key] for key in ['features','manifest','feature_receipt','targets','head','history']},
        feature_file_sha256=base.SHA(get('features')),input_manifest_sha256=base.SHA(get('manifest')),
        prior_feature_receipt_sha256=base.SHA(get('feature_receipt')),source_targets_sha256=base.SHA(get('targets')),
        prior_terminal_head_sha256=base.SHA(get('head')),prior_history_sha256=base.SHA(get('history')),
        extractor_state_sha256=receipt['extractor_state_sha256'],A_checkpoint_sha256=receipt['A_checkpoint_sha256'],
        shape=list(data['features'].shape),cache_features_labels_weights_groups_metadata_exact=True,all_rows_TRAIN=True,
        target_logp_array_sha256=base.ARRAY_SHA(targets['target_logp'],'<f8'),A_logits_array_sha256=base.ARRAY_SHA(targets['A_logits'],'<f8'),
        features_not_copied_to_new_artifact=True,targets_not_copied_to_new_artifact=True,new_feature_forward_rows=0,new_A_target_rows=0,
        new_encoder_forward_batches=0,target_only_forward_rows=0,development_forward_rows=0,calibration_fits=0)
    data={key:torch.from_numpy(value).double() if key in ['features','multiplicity'] else torch.from_numpy(value) for key,value in data.items()}
    data.update(rows=rows,a_head=a_head,receipt=proof)
    return data,torch.from_numpy(targets['target_logp']),prior_head,result,base.READ(get('history'))


def prepare_plan():
    design_path=HERE/'design.json' if (HERE/'design.json').is_file() else HERE/'design.draft.json'
    design=base.READ(design_path);assert design['contrast']['optimizer']==SETTINGS
    paths=dict(design=REL(HERE/'design.json'),fitter=REL(__file__),S_solver=REL(S_PATH),protocol='experiments/2026-10-03_input_contract/frozen_protocol.json')
    files=set(paths.values())|{REL(design_path)};arms={}
    for arm,home in HOMES.items():
        prior=arm[:-4];pp=base.READ(home/'training_plan.json')
        assert pp['optimizer']==dict(SETTINGS,max_iter=500,max_eval=1000)
        assert pp['role_weights']==S.ROLE_WEIGHTS and pp['consistency']==S.CONSISTENCY
        ae=dict(prior_arm=prior,prior_plan=REL(home/'training_plan.json'),prior_summary=REL(home/'runs/summary.json'),prior_fitter=pp['paths']['fitter'],per_seed={})
        files.update(ae[key] for key in ['prior_plan','prior_summary','prior_fitter'])
        for seed in [42,43,44]:
            entry={key:pp['per_seed'][str(seed)][key] for key in ['initial_model','config']}
            for key,name in [('features','features.npz'),('manifest','input_manifest.json'),('feature_receipt','feature_receipt.json'),('targets','source_targets.npz'),
                ('summary','summary.json'),('register','fit_register.json'),('result','result.json'),('head','terminal_head.pt'),('history','history.json')]:
                entry[key]=REL(home/f'runs/seed{seed}/{name}');files.add(entry[key])
            files.add(entry['initial_model']['checkpoint_path']);ae['per_seed'][str(seed)]=entry
        arms[arm]=ae
    for module in list(sys.modules.values())+[S,S.L]:
        filename=getattr(module,'__file__',None)
        if filename:
            p=Path(filename).resolve()
            if p.is_file() and p.suffix=='.py' and p.is_relative_to(ROOT) and '.venv' not in p.parts:files.add(REL(p))
    pending=sorted(p for p in files if not (ROOT/p).is_file());sources={p:base.SHA(ROOT/p) for p in sorted(files) if (ROOT/p).is_file()}
    for p,h in design['sources_sha256'].items():assert base.SHA(ROOT/p)==h;sources[p]=h
    plan=dict(status='draft_pending_registered_design' if pending else 'draft_ready_for_training_registration',created_utc=base.NOW(),
        arms=['Y2000','Z2000'],seeds=[42,43,44],output_dir='runs',paths=paths,per_arm=arms,sources_sha256=sources,pending_paths=pending,
        optimizer=SETTINGS,role_weights=S.ROLE_WEIGHTS,consistency=S.CONSISTENCY,runtime=pp['runtime'],
        objective_source_sha256=hashlib.sha256(inspect.getsource(objective).encode()).hexdigest(),
        solver_source_sha256=hashlib.sha256(inspect.getsource(S.solve).encode()).hexdigest(),
        lbfgs_step_source_sha256=hashlib.sha256(inspect.getsource(torch.optim.LBFGS.step).encode()).hexdigest(),
        cache_policy='Read corresponding immutable prior500 cache in place; no feature/target copies or extraction',
        prefix_policy='Every original500 closure record must exactly match the new prefix, excluding only elapsed_seconds; save any mismatch and stop without a repeat fit',
        fit_order=[dict(arm=arm,seed=seed) for arm in ['Y2000','Z2000'] for seed in [42,43,44]],
        expected_new_head_fits=6,expected_new_feature_forward_rows=0,expected_new_A_target_rows=0,expected_new_encoder_forward_batches=0,
        expected_development_forward_rows=0,expected_new_captures=0,expected_calibration_fits=0,
        registration_instructions='Root reviews and registers training_plan.json status registered_before_training with registered_utc before any head scoring or optimizer execution')
    original.verify_sources(plan);base.write(HERE/'training_plan.draft.json',plan)
    print(json.dumps(dict(status=plan['status'],pending_paths=pending,sources=len(sources),new_head_fits=6,new_feature_or_target_rows=0)),flush=True)


def execute(plan_path):
    plan=base.READ(plan_path);assert plan['status']=='registered_before_training' and not plan['pending_paths']
    assert plan['arms']==['Y2000','Z2000'] and plan['seeds']==[42,43,44] and plan['output_dir']=='runs'
    assert ROOT/plan['paths']['fitter']==Path(__file__).resolve()
    original.verify_sources(plan);design=base.READ(ROOT/plan['paths']['design'])
    assert design['status'].startswith('registered_') and plan['optimizer']==design['contrast']['optimizer']==SETTINGS
    assert plan['role_weights']==S.ROLE_WEIGHTS and plan['consistency']==S.CONSISTENCY
    assert plan['objective_source_sha256']==hashlib.sha256(inspect.getsource(objective).encode()).hexdigest()
    assert plan['solver_source_sha256']==hashlib.sha256(inspect.getsource(S.solve).encode()).hexdigest()
    assert plan['lbfgs_step_source_sha256']==hashlib.sha256(inspect.getsource(torch.optim.LBFGS.step).encode()).hexdigest()
    output=HERE/'runs';output.mkdir(exist_ok=False);arms={arm:dict(seeds={}) for arm in plan['arms']}
    for item in plan['fit_order']:
        arm,seed=item['arm'],item['seed'];entry=plan['per_arm'][arm]['per_seed'][str(seed)];ae=plan['per_arm'][arm]
        folder=output/arm/f'seed{seed}';folder.mkdir(parents=True,exist_ok=False)
        data,targets,prior_head,prior_result,prior_history=cache_data(plan,arm,seed)
        # One explicit TRAIN-head readout verifies initialization before the sole optimizer call.
        initial=S.readout(data['features'],data['y'],data['multiplicity'],data['group'],data['rows'],data['a_head']['weight'],data['a_head']['bias'],targets)
        assert initial==prior_result['comparisons']['A'] and abs(initial['known_source_anchor'])<=1e-14
        data['receipt']['initial_A_TRAIN_readout_exact_prior500']=True;data['receipt']['initial_A_objective']=initial['total_objective']
        base.write(folder/'cache_receipt.json',data['receipt'])
        identity=dict(plan_sha256=base.SHA(plan_path),fitter_sha256=base.SHA(__file__),design_sha256=base.SHA(ROOT/plan['paths']['design']),
            prior_plan_sha256=base.SHA(ROOT/ae['prior_plan']),prior_summary_sha256=base.SHA(ROOT/ae['prior_summary']),prior_terminal_head_sha256=base.SHA(ROOT/entry['head']),
            A_checkpoint_sha256=entry['initial_model']['checkpoint_sha256'],feature_file_sha256=base.SHA(ROOT/entry['features']),
            input_manifest_sha256=base.SHA(ROOT/entry['manifest']),source_targets_sha256=base.SHA(ROOT/entry['targets']),
            prior_feature_receipt_sha256=base.SHA(ROOT/entry['feature_receipt']),cache_receipt_sha256=base.SHA(folder/'cache_receipt.json'))
        base.write(folder/'fit_register.json',dict(status='registered_before_optimizer_execution',registered_utc=base.NOW(),arm=arm,seed=seed,identity=identity,
            settings=SETTINGS,role_weights=S.ROLE_WEIGHTS,consistency=S.CONSISTENCY,cache_receipt=data['receipt'],targets_detached=True,
            initialization='Fresh original A head',reference_500_head_used_only_for_TRAIN_readout=True))
        result=S.solve(folder,data,SETTINGS,seed,targets,prior_head)
        prior_label=ae['prior_arm']+'500';rename={'A':'A','L':prior_label,'S':arm}
        for field in ['comparisons','parameter_changes_from_A']:result[field]={rename[k]:v for k,v in result[field].items()}
        history=base.READ(folder/'history.json');prefix=prefix_check(prior_history,history)
        assert result['comparisons']['A']==initial
        assert result['comparisons'][prior_label]==prior_result['comparisons'][ae['prior_arm']]
        result.update(arm=arm,subtype='paired_solver_budget_sensitivity',prior_500_history_prefix=prefix,
            prior_terminal_head_sha256=identity['prior_terminal_head_sha256'],
            interpretation='Only max_iter/max_eval increased; sole terminal result, no budget selection or convergence claim from stopping flags',
            initial_A_objective_exact_prior500=True,initial_A_anchor=initial['known_source_anchor'],
            TRAIN_objective_delta_vs_prior500=result['comparisons'].get(arm,{}).get('total_objective',float('nan'))-prior_result['comparisons'][ae['prior_arm']]['total_objective'] if result['failure'] is None else None)
        if not prefix['exact']:result['comparison_integrity_failure']='Existing500 closure prefix differs; inspect before any continuation'
        base.write(folder/'result.json',result)
        summary=dict(status=result['status'],arm=arm,seed=seed,identity=identity,cache_receipt=data['receipt'],stop=result['stop'],
            result_path=REL(folder/'result.json'),result_sha256=base.SHA(folder/'result.json'),fit_register_sha256=base.SHA(folder/'fit_register.json'),
            prior_500_history_prefix=prefix,new_head_fits=1,new_parameter_fits=1,new_neural_fits=1,new_feature_forward_rows=0,new_A_target_rows=0,
            new_encoder_forward_batches=0,development_forward_rows=0,calibration_fits=0)
        base.write(folder/'summary.json',summary);arms[arm]['seeds'][str(seed)]=summary
        base.write(output/'progress.json',dict(completed_fits=[dict(arm=a,seed=int(k)) for a,v in arms.items() for k in v['seeds']],updated_utc=base.NOW()))
        if result['failure'] is not None or not prefix['exact']:
            base.write(output/'summary.json',dict(status='stopped_on_recorded_fit_or_integrity_failure',arms=arms,completed_utc=base.NOW(),
                plan_sha256=base.SHA(plan_path),fitter_sha256=base.SHA(__file__),new_head_fits=sum(len(v['seeds']) for v in arms.values())))
            raise RuntimeError('Registered fit failed or prior500 prefix mismatch; artifacts retained, no automatic repeat')
        del data,targets,prior_head,prior_result,prior_history;gc.collect()
    original.verify_sources(plan)
    base.write(output/'summary.json',dict(status='paired_training_only_solves_terminal',completed_utc=base.NOW(),arms=arms,
        plan_sha256=base.SHA(plan_path),fitter_sha256=base.SHA(__file__),subtype='paired_solver_budget_sensitivity',new_head_fits=6,new_parameter_fits=6,new_neural_fits=6,
        new_feature_forward_rows=0,new_A_target_rows=0,new_encoder_forward_batches=0,new_captures=0,development_forward_rows=0,source_reference_forward_rows=0,
        calibration_fits=0,gate_readouts=0,all_prior_500_history_prefixes_exact=True,all_initial_A_objectives_exact=True,
        features_and_targets_reused_in_place=True,policy_adopted=False,final_test_opened=False,sources_unchanged=True))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);actions=parser.add_mutually_exclusive_group(required=True)
    actions.add_argument('--prepare-plan',action='store_true');actions.add_argument('--execute',action='store_true');parser.add_argument('--plan',type=Path,default=HERE/'training_plan.json');args=parser.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    with torch.backends.nnpack.flags(enabled=False):
        if args.prepare_plan:prepare_plan()
        else:execute(args.plan.resolve())
