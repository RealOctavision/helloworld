"""AE: append admitted TRAIN features and reuse the unchanged AD gate solver."""
import argparse
import copy
import importlib.util
import importlib.metadata
from pathlib import Path
import types
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
spec = importlib.util.spec_from_file_location('AE_training_preparation', HERE/'prepare_training.py')
prep = importlib.util.module_from_spec(spec); spec.loader.exec_module(prep)
AD = prep.AD
READ,SHA,WRITE,REL = AD.READ,AD.sha,AD.write,AD.REL
SEEDS = AD.SEEDS


def recipe_check(design):
    assert design['scope']['seeds'] == SEEDS
    assert design['gate']['L2_coefficient'] == AD.L2 and design['gate']['gate_cut'] == .5
    assert all(design['gate']['optimizer'][k] == v for k,v in AD.SETTINGS.items())
    assert design['training_data']['weights']['role_total_weights'] == [.25]*4
    assert design['training_data']['weights']['old_new_total_each_native_role'] == [.125,.125]


def prepare_plan():
    design_path = HERE/('design.json' if (HERE/'design.json').exists() else 'design.draft.json')
    design = READ(design_path); recipe_check(design)
    old_plan_path = HERE.parent/'2026-10-04_domain_selector/training_plan.json'
    old_plan = READ(old_plan_path)
    paths = dict(design=REL(design_path), fitter=REL(__file__), preparer=REL(HERE/'prepare_training.py'),
        reused_AD_solver=REL(prep.AD_PATH), AD_plan=REL(old_plan_path), readiness=old_plan['paths']['readiness'],
        training_admission=REL(HERE/'training/admission.json'),
        training_manifest=REL(HERE/'training/admitted_data/input_manifest.json'),
        training_inputs=REL(HERE/'training/admitted_data/inputs.npz'))
    files = {ROOT/v for k,v in paths.items() if not k.startswith('training_')}
    files.update(prep.model_source_files())
    pending = []
    if design_path.name != 'design.json': pending.append('registered design.json before extraction/fits')
    for k,v in paths.items():
        if k.startswith('training_'):
            if (ROOT/v).exists(): files.add(ROOT/v)
            else: pending.append('frozen '+k)
    readiness = READ(ROOT/paths['readiness'])
    assert readiness['training_ready']
    assert SHA(ROOT/paths['readiness']) == design['training_data']['existing_bank_reference']['sha256']
    entries = {}
    for seed in SEEDS:
        entry = copy.deepcopy(old_plan['per_seed'][str(seed)])
        entry['old_cache_paths'] = entry.pop('cache_paths')
        entry['old_shape'] = entry.pop('shape')
        entry['model_config'] = entry['fixed_experts']['U']['config']
        folder = HERE/'runs/training_features'/f'seed{seed}'
        entry['cache_paths'] = dict(features=REL(folder/'features.npz'),manifest=REL(folder/'input_manifest.json'),
            feature_receipt=REL(folder/'feature_receipt.json'),summary=REL(folder/'feature_receipt.json'))
        files.update(ROOT/v for v in entry['old_cache_paths'].values())
        info = entry['original_A_checkpoint']
        assert design['frozen_experts_and_operating_points'][str(seed)]['A_encoder']['checkpoint_sha256'] == info['checkpoint_sha256']
        files.update(ROOT/info[k] for k in ['checkpoint_path','class_order_source'])
        entries[str(seed)] = entry
    plan = dict(status='draft_before_training',created_utc=AD.UTC(),paths=paths,seeds=SEEDS,output_dir='runs',
        per_seed=entries,optimizer=AD.SETTINGS,L2_coefficient=AD.L2,gate_cut=.5,role_total_weights=[.25]*4,
        old_native_weight_scale=.5,new_native_role_multiplicity_sum=800.,new_A_feature_batch_size=1,
        feature_dtype='float32',fit_dtype='float64',new_expert_fits=0,calibration_fits=0,
        source_arrays_are_TRAIN_only=True, pending=pending,
        dependency_versions={name:importlib.metadata.version(name) for name in ['torch','numpy','cesnet-models']})
    if not any(p.startswith('frozen training_') for p in pending):
        manifest, raw, y = prep.admission_data(plan)
        plan['admitted_new_TRAIN_rows'] = len(raw)
        plan['admitted_new_known_rows'] = int((y>=0).sum())
        plan['admitted_new_outside_rows'] = int((y<0).sum())
        plan['new_A_feature_forward_rows'] = plan['new_A_feature_forward_batches'] = 3*len(raw)
        plan['training_cells'] = manifest['cells']
    else:
        plan['admitted_new_TRAIN_rows'] = None
        plan['maximum_new_A_feature_forward_rows'] = plan['maximum_new_A_feature_forward_batches'] = 72
    plan['sources_sha256'] = {prep.source_key(p):SHA(p) for p in sorted(files)}
    WRITE(HERE/'training_plan.draft.json',plan)
    print(AD.json.dumps(dict(path=REL(HERE/'training_plan.draft.json'),sha256=SHA(HERE/'training_plan.draft.json'),
        pending=pending,admitted_new_TRAIN_rows=plan['admitted_new_TRAIN_rows'],new_gate_fits=0,new_encoder_forwards=0)))


def self_check():
    # One unequal-count example proves old/new role weights and resulting weighted moments.
    old_group = np.array([0,0,1,1,2,2,3,3],np.int64)
    old_m = np.array([1,3,400,1200,1,2,1000,600],np.float64)
    new_y = np.array([1,1,-1],np.int64)
    m,new_group = prep.combined_weights(old_m,old_group,new_y)
    group = np.r_[old_group,new_group]
    features = np.arange(22,dtype=np.float64).reshape(11,2)
    x,d,q,mu,std,zero = AD.weights_and_standardize(features,m,group)
    expected = np.array([.0625,.1875,.03125,.09375,1/12,1/6,.078125,.046875,.0625,.0625,.125])
    assert np.allclose(q.numpy(),expected,rtol=0,atol=1e-15)
    mean = expected@features; variance = expected@((features-mean)**2)
    assert np.allclose(mu.numpy(),mean,rtol=0,atol=1e-14)
    assert np.allclose(std.numpy(),np.sqrt(variance),rtol=0,atol=1e-14)
    assert np.array_equal(m[[0,1,4,5]],old_m[[0,1,4,5]])
    print(AD.json.dumps(dict(status='synthetic_AE_old_new_role_weights_and_moments_passed',
        maximum_q_error=float(np.max(abs(q.numpy()-expected))),new_encoder_forwards=0,new_fits=0)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare-plan',action='store_true');parser.add_argument('--self-check',action='store_true')
    parser.add_argument('--plan',type=Path);parser.add_argument('--plan-sha');parser.add_argument('--all-seeds',action='store_true')
    args = parser.parse_args()
    if args.self_check: self_check(); return
    if args.prepare_plan: prepare_plan(); return
    assert args.plan and args.plan_sha and args.all_seeds and SHA(args.plan)==args.plan_sha
    plan = READ(args.plan)
    assert plan['status']=='registered_before_training' and plan['registered_utc'] and not plan['pending']
    assert plan['seeds']==SEEDS and plan['optimizer']==AD.SETTINGS and plan['L2_coefficient']==AD.L2
    assert plan['gate_cut']==.5 and plan['role_total_weights']==[.25]*4
    assert plan['old_native_weight_scale']==.5 and plan['new_native_role_multiplicity_sum']==800.
    assert plan['new_A_feature_batch_size']==1
    assert (ROOT/plan['paths']['fitter']).resolve()==Path(__file__).resolve()
    AD.verify_sources(plan)
    design = READ(ROOT/plan['paths']['design']);recipe_check(design)
    assert Path(plan['paths']['design']).name=='design.json' and design['status'].startswith('registered_')
    assert READ(ROOT/plan['paths']['readiness'])['training_ready']
    manifest,raw,y = prep.admission_data(plan)
    assert len(raw)==plan['admitted_new_TRAIN_rows'] and 3*len(raw)==plan['new_A_feature_forward_rows']
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    torch.backends.nnpack.set_flags(False)
    output = HERE/plan['output_dir'];output.mkdir(exist_ok=False)
    summary = dict(status='AE_TRAIN_feature_preparation_running',started_utc=AD.UTC(),plan_sha256=args.plan_sha,
        fitter_sha256=SHA(__file__),preparer_sha256=SHA(HERE/'prepare_training.py'),reused_AD_solver_sha256=SHA(prep.AD_PATH),
        seeds={},training_features={},new_gate_fits=0,new_encoder_forwards=0,new_encoder_forward_batches=0,
        development_forward_rows=0,calibration_fits=0,expert_fits=0)
    WRITE(output/'summary.json',summary)
    try:
        runtime_plan = copy.deepcopy(plan)
        # Pin all derived feature artifacts before any optimizer; registered input plan remains immutable.
        for seed in SEEDS:
            receipt = prep.prepare_seed(plan,args.plan_sha,seed)
            summary['training_features'][str(seed)] = receipt
            summary['new_encoder_forwards'] += receipt['new_feature_forward_rows']
            summary['new_encoder_forward_batches'] += receipt['new_feature_forward_batches']
            for path in runtime_plan['per_seed'][str(seed)]['cache_paths'].values():
                runtime_plan['sources_sha256'][path] = SHA(ROOT/path)
            WRITE(output/'summary.json',summary)
        runtime_plan['parent_registered_plan_sha256'] = args.plan_sha
        runtime_plan['features_frozen_utc'] = AD.UTC()
        WRITE(output/'prepared_training_plan.json',runtime_plan)
        summary['prepared_training_plan_sha256'] = SHA(output/'prepared_training_plan.json')
        summary['status'] = 'TRAIN_gate_fits_running';WRITE(output/'summary.json',summary)
        # Reuse AD.solve bytecode unchanged, with explicit AE paths and TRAIN-cache loader.
        # Its objective, standardization, optimizer, stopping and diagnostic functions stay AD's.
        context = dict(AD.solve.__globals__, HERE=HERE, __file__=__file__, loadtrain=prep.loadtrain)
        solve = types.FunctionType(AD.solve.__code__,context,'AE_reused_AD_solve')
        for seed in SEEDS:
            result = solve(runtime_plan,args.plan_sha,seed)
            summary['seeds'][str(seed)] = result; summary['new_gate_fits'] += 1
            WRITE(output/'summary.json',summary)
            print(AD.json.dumps(dict(seed=seed,status=result['status'],terminal_objective=result['terminal_objective'],stop=result['stop'])),flush=True)
        AD.verify_sources(runtime_plan)
        summary.update(status='all_three_TRAIN_gates_terminal',completed_utc=AD.UTC(),sources_unchanged_at_end=True)
        WRITE(output/'summary.json',summary)
    except Exception as exc:
        summary.update(status='failed_no_retry',failure=f'{type(exc).__name__}: {exc}',failed_utc=AD.UTC())
        WRITE(output/'summary.json',summary)
        raise


if __name__=='__main__': main()
