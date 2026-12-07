"""AF: one old-support, AE-cell-mass-matched TRAIN gate per seed."""
import argparse
import copy
import importlib.util
from pathlib import Path
import types
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
spec=importlib.util.spec_from_file_location('AF_training_preparation',HERE/'prepare_training.py')
prep=importlib.util.module_from_spec(spec);spec.loader.exec_module(prep)
AD=prep.AD
READ,SHA,WRITE,REL=AD.READ,AD.sha,AD.write,AD.REL


def recipe_check(design):
    assert design['seeds']==AD.SEEDS and design['training']['optimizer']==AD.SETTINGS
    assert design['training']['L2_coefficient']==.001 and design['training']['gate_cut']==.5
    assert design['training']['role_total_weights']==[.25]*4
    assert design['training']['new_native_input_rows']==0


def prepare_plan():
    design_path=HERE/('design.json' if (HERE/'design.json').exists() else 'design.draft.json')
    design=READ(design_path);recipe_check(design)
    ae_folder=HERE.parent/'2026-10-04_domain_coverage'
    ae_plan_path=ae_folder/'runs/prepared_training_plan.json';ae_plan=READ(ae_plan_path)
    ae_summary=READ(ae_folder/'runs/summary.json')
    assert ae_summary['status']=='all_three_TRAIN_gates_terminal'
    assert ae_summary['prepared_training_plan_sha256']==SHA(ae_plan_path)
    paths=dict(design=REL(design_path),fitter=REL(__file__),preparer=REL(HERE/'prepare_training.py'),
        reused_AD_solver=REL(prep.AE.AD_PATH),reused_AE_preparer=REL(prep.AE_PATH),
        readiness=ae_plan['paths']['readiness'],AE_plan=REL(ae_plan_path),AE_summary=REL(ae_folder/'runs/summary.json'))
    files={ROOT/p for p in paths.values()}
    entries={}
    for seed in AD.SEEDS:
        entry=copy.deepcopy(ae_plan['per_seed'][str(seed)])
        entry['AE_new_manifest']=entry['cache_paths']['manifest']
        entry['AE_feature_receipt']=entry['cache_paths']['feature_receipt']
        files.update(ROOT/p for p in [entry['AE_new_manifest'],entry['AE_feature_receipt'],*entry['old_cache_paths'].values()])
        receipt=HERE/'runs/training_weights'/f'seed{seed}'/'feature_receipt.json'
        entry['cache_paths']=dict(features=entry['old_cache_paths']['features'],manifest=entry['old_cache_paths']['manifest'],
            feature_receipt=REL(receipt),summary=REL(receipt))
        entries[str(seed)]=entry
    plan=dict(status='draft_before_training',created_utc=AD.UTC(),paths=paths,seeds=AD.SEEDS,output_dir='runs',
        per_seed=entries,optimizer=AD.SETTINGS,L2_coefficient=.001,gate_cut=.5,role_total_weights=[.25]*4,
        source_arrays_are_TRAIN_only=True,new_encoder_forwards=0,new_native_input_rows=0,new_gate_fits=3,
        pending=[] if design_path.name=='design.json' else ['registered design.json before any gate fit'])
    for seed in AD.SEEDS:
        m,proof=prep.weight_inputs(plan,seed)
        entry=plan['per_seed'][str(seed)]
        assert proof['old_native_rows']==70 and proof['old_native_sessions']==68
        entry['AF_multiplicity_sha256']=prep.ASHA(m,'<f8');entry['cell_mass_control']=proof
    plan['sources_sha256']={REL(p):SHA(p) for p in sorted(files)}
    WRITE(HERE/'training_plan.draft.json',plan)
    print(AD.json.dumps(dict(path=REL(HERE/'training_plan.draft.json'),sha256=SHA(HERE/'training_plan.draft.json'),
        pending=plan['pending'],old_native_rows=70,old_native_sessions=68,all_18_cells_supported=True,
        maximum_cell_q_error=max(v['cell_mass_control']['maximum_cell_q_error'] for v in entries.values()),
        new_fits=0,new_encoder_forwards=0)))


def self_check():
    rows=[dict(group=0),dict(group=1,service='a',mode='f',capture_id='a1'),
          dict(group=1,service='a',mode='f',capture_id='a2'),dict(group=1,service='b',mode='f',capture_id='b1'),
          dict(group=2),dict(group=3,service='o',mode='f',capture_id='o1')]
    group=np.array([0,1,1,1,2,3]);m=np.array([100.,200.,600.,800.,50.,1600.])
    new=[dict(service='a',mode='f',y=0),dict(service='o',mode='f',y=-1)]
    result,proof=prep.reweight(m,group,rows,new)
    assert np.array_equal(result,np.array([100.,300.,900.,400.,50.,1600.]))
    assert proof['all_new_cells_have_old_support'] and proof['maximum_cell_q_error']==0
    print(AD.json.dumps(dict(status='synthetic_cell_mass_and_old_within_cell_ratios_passed',new_fits=0,new_encoder_forwards=0)))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare-plan',action='store_true');parser.add_argument('--self-check',action='store_true')
    parser.add_argument('--plan',type=Path);parser.add_argument('--plan-sha');parser.add_argument('--all-seeds',action='store_true')
    args=parser.parse_args()
    if args.self_check:self_check();return
    if args.prepare_plan:prepare_plan();return
    assert args.plan and args.plan_sha and args.all_seeds and SHA(args.plan)==args.plan_sha
    plan=READ(args.plan)
    assert plan['status']=='registered_before_training' and plan['registered_utc'] and not plan['pending']
    assert plan['seeds']==AD.SEEDS and plan['optimizer']==AD.SETTINGS and plan['L2_coefficient']==.001
    assert plan['gate_cut']==.5 and plan['role_total_weights']==[.25]*4
    assert plan['new_encoder_forwards']==plan['new_native_input_rows']==0
    assert (ROOT/plan['paths']['fitter']).resolve()==Path(__file__).resolve()
    AD.verify_sources(plan);design=READ(ROOT/plan['paths']['design']);recipe_check(design)
    assert Path(plan['paths']['design']).name=='design.json' and design['status'].startswith('registered_')
    assert READ(ROOT/plan['paths']['readiness'])['training_ready']
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    output=HERE/plan['output_dir'];output.mkdir(exist_ok=False)
    summary=dict(status='TRAIN_weights_preparation_running',started_utc=AD.UTC(),plan_sha256=args.plan_sha,
        fitter_sha256=SHA(__file__),preparer_sha256=SHA(HERE/'prepare_training.py'),
        reused_AD_solver_sha256=SHA(prep.AE.AD_PATH),seeds={},training_weights={},new_gate_fits=0,
        new_encoder_forwards=0,new_feature_rows=0,development_forward_rows=0,calibration_fits=0,expert_fits=0)
    WRITE(output/'summary.json',summary)
    try:
        runtime_plan=copy.deepcopy(plan)
        for seed in AD.SEEDS:
            receipt=prep.prepare_seed(plan,args.plan_sha,seed);summary['training_weights'][str(seed)]=receipt
            for path in [receipt['multiplicity_path'],*runtime_plan['per_seed'][str(seed)]['cache_paths'].values()]:
                runtime_plan['sources_sha256'][path]=SHA(ROOT/path)
        runtime_plan['parent_registered_plan_sha256']=args.plan_sha
        WRITE(output/'prepared_training_plan.json',runtime_plan)
        summary['prepared_training_plan_sha256']=SHA(output/'prepared_training_plan.json')
        summary['status']='TRAIN_gate_fits_running';WRITE(output/'summary.json',summary)
        context=dict(AD.solve.__globals__,HERE=HERE,__file__=__file__,loadtrain=prep.loadtrain)
        solve=types.FunctionType(AD.solve.__code__,context,'AF_reused_AD_solve')
        for seed in AD.SEEDS:
            result=solve(runtime_plan,args.plan_sha,seed);summary['seeds'][str(seed)]=result;summary['new_gate_fits']+=1
            WRITE(output/'summary.json',summary)
            print(AD.json.dumps(dict(seed=seed,status=result['status'],terminal_objective=result['terminal_objective'],stop=result['stop'])),flush=True)
        AD.verify_sources(runtime_plan)
        summary.update(status='all_three_TRAIN_gates_terminal',completed_utc=AD.UTC(),sources_unchanged_at_end=True)
        WRITE(output/'summary.json',summary)
    except Exception as exc:
        summary.update(status='failed_no_retry',failure=f'{type(exc).__name__}: {exc}',failed_utc=AD.UTC())
        WRITE(output/'summary.json',summary);raise


if __name__=='__main__':main()
