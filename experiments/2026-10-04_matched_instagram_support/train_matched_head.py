"""U: fresh Instagram support within fixed S native service-mode weights."""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import copy
import gc
import hashlib
import importlib.util
import inspect
import json
import shutil
import sys
import numpy as np
import torch
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
S_PATH=HERE.parent/'2026-10-04_native_known_coverage/train_coverage_head.py'
spec=importlib.util.spec_from_file_location('U_immutable_S_fit',S_PATH)
S=importlib.util.module_from_spec(spec);spec.loader.exec_module(S)
base,original,arrays=S.base,S.original,S.arrays
objective=S.objective
RULE=dict(service='instagram',modes=['fullpage','document_only'],new_sessions_per_mode=2,
    existing_weight_scale=.5,new_share_of_original_cell_per_session=.25,
    native_total_effective_weight=1600.,service_mode_conservation_atol=1e-10)


def cell_weights(rows,weights):
    cells={}
    for row,value in zip(rows,weights):
        if row['group']==1:
            cells.setdefault(row['service']+'/'+row['mode'],[]).append(value)
    return {key:float(np.asarray(values,np.float64).sum()) for key,values in sorted(cells.items())}


def reweight(old_rows,old_weights,new_rows):
    if not new_rows:
        return old_weights.copy(),dict(zero_addition=True)
    assert len(new_rows)==4 and all(row['service']=='instagram' for row in new_rows)
    before=cell_weights(old_rows,old_weights)
    assert len(before)==12
    weights=old_weights.copy()
    changed=np.asarray([row['group']==1 and row.get('service')=='instagram' for row in old_rows])
    weights[changed]*=.5
    added=np.empty(4,np.float64)
    for mode in RULE['modes']:
        positions=[i for i,row in enumerate(new_rows) if row['mode']==mode]
        assert len(positions)==2
        added[positions]=before['instagram/'+mode]*.25
    weights=np.concatenate([weights,added])
    combined=old_rows+[dict(row,group=1) for row in new_rows]
    after=cell_weights(combined,weights)
    assert np.array_equal(weights[:len(old_rows)][~changed],old_weights[~changed])
    assert np.array_equal(weights[:len(old_rows)][changed],old_weights[changed]*.5)
    errors={key:abs(after[key]-value) for key,value in before.items()}
    assert all(value<=RULE['service_mode_conservation_atol'] for value in errors.values())
    assert abs(sum(after.values())-1600)<=1e-9
    return weights,dict(cells={key:dict(before=before[key],after=after[key],abs_error=errors[key]) for key in before},
        maximum_absolute_error=max(errors.values()),atol=RULE['service_mode_conservation_atol'],all_preserved=True,
        unchanged_non_instagram_row_weights=True,old_instagram_weight_scale=.5,
        new_session_weights=added.tolist(),native_total_before=sum(before.values()),native_total_after=sum(after.values()))


def prepare_seed(plan,seed,folder,manifest,raw):
    entry=plan['per_seed'][str(seed)]
    def verify(path,expected=None):
        assert path in plan['sources_sha256']
        digest=base.verified(ROOT/path,plan['sources_sha256'][path])
        assert expected is None or digest==expected
        return digest
    s_summary=base.READ(ROOT/plan['paths']['S_summary']);saved=base.READ(ROOT/entry['S_summary'])
    assert s_summary['plan_sha256']==verify(plan['paths']['S_plan']) and s_summary['fitter_sha256']==verify(plan['paths']['S_fitter'])
    assert saved==s_summary['seeds'][str(seed)] and saved['status']=='terminal_iterate_recorded'
    verify(entry['S_register'],saved['fit_register_sha256']);register=base.READ(ROOT/entry['S_register'])
    assert register['identity']==saved['identity']
    verify(entry['S_feature_receipt'],saved['identity']['feature_receipt_sha256'])
    receipt=base.READ(ROOT/entry['S_feature_receipt']);assert receipt==saved['feature_receipt']==register['feature_receipt']
    assert receipt['extractor_state_unchanged'] and receipt['source_target_file_bytes_exact_L']
    verify(entry['S_features'],receipt['feature_file_sha256']);verify(entry['S_manifest'],receipt['input_manifest_sha256'])
    old=arrays(ROOT/entry['S_features']);old_rows=base.READ(ROOT/entry['S_manifest'])['rows']
    for key,dtype,field in [('features','<f4','feature_array_sha256'),('y','<i8','labels_sha256'),
            ('group','<i8','group_sha256'),('multiplicity','<f8','multiplicity_float64_sha256')]:
        assert base.ARRAY_SHA(old[key],dtype)==receipt[field]
    assert old['features'].shape==(len(old_rows),448) and old['features'].dtype==np.float32
    assert all(row['split']=='train' and row['group']==int(old['group'][i]) and row['y']==int(old['y'][i])
        and row['multiplicity']==old['multiplicity'][i] for i,row in enumerate(old_rows))
    assert np.allclose([old['multiplicity'][old['group']==role].sum() for role in range(4)],[100000,1600,4800,1600],rtol=0,atol=1e-9)
    assert not {row['capture_id'] for row in manifest['rows']} & {row['capture_id'] for row in old_rows if 'capture_id' in row}
    multiplicity,conservation=reweight(old_rows,old['multiplicity'],manifest['rows'])
    verify(entry['S_targets'],saved['identity']['source_targets_sha256'])
    shutil.copyfile(ROOT/entry['S_targets'],folder/'source_targets.npz')
    targets=arrays(folder/'source_targets.npz')
    assert targets['target_logp'].shape==targets['A_logits'].shape==(100000,20)
    assert targets['target_logp'].dtype==np.float64 and np.isfinite(targets['target_logp']).all()
    info=entry['initial_model'];verify(info['checkpoint_path'],info['checkpoint_sha256'])
    initial=torch.load(ROOT/info['checkpoint_path'],map_location='cpu',weights_only=True)
    initial_sha=base.state_digest(initial)
    assert initial_sha==receipt['extractor_state_sha256'] and info['checkpoint_sha256']==receipt['A_checkpoint_sha256']
    model=base.teacher.make_model(entry['config']);model.load_state_dict(initial,strict=True);model.eval().requires_grad_(False)
    assert not any(module.training for module in model.modules()) and not any(p.requires_grad for p in model.parameters())
    captures=[]
    hook=model.backbone.classifier.register_forward_pre_hook(lambda module,args:captures.append(args[0].detach().clone()))
    try:
        with torch.inference_mode():
            logits=model(torch.from_numpy(base.r.runner.clip(raw)))
            assert len(captures)==1 and captures[0].shape==(4,448)
            reconstructed=F.linear(captures[0],initial['backbone.classifier.weight'],initial['backbone.classifier.bias'])
            error=float((logits-reconstructed).abs().max())
            assert error<=1e-6 and torch.isfinite(captures[0]).all()
            new_features=captures[0].numpy().copy()
    finally:hook.remove()
    assert base.state_digest(model.state_dict())==initial_sha
    features=np.concatenate([old['features'],new_features])
    y=np.concatenate([old['y'],np.asarray([row['y'] for row in manifest['rows']],np.int64)])
    group=np.concatenate([old['group'],np.ones(4,np.int64)])
    rows=copy.deepcopy(old_rows)
    for i,row in enumerate(rows):
        if row['group']==1 and row.get('service')=='instagram':
            row['S_original_multiplicity']=row['multiplicity'];row['multiplicity']=float(multiplicity[i])
    for i,row in enumerate(manifest['rows']):
        rows.append(dict(copy.deepcopy(row),id='U_native_known:'+row['id'],native_id=row['id'],group=1,group_name='native_known',
            input_index=i,pool_source='U_fresh_instagram_TRAIN4',multiplicity=float(multiplicity[len(old_rows)+i])))
    assert np.array_equal(features[:len(old_rows)],old['features']) and np.array_equal(y>=0,group<2)
    for role in [0,2,3]:
        mask=old['group']==role
        assert np.array_equal(multiplicity[:len(old_rows)][mask],old['multiplicity'][mask])
    np.savez_compressed(folder/'features.npz',features=features,y=y,multiplicity=multiplicity,group=group)
    base.write(folder/'input_manifest.json',dict(rows=rows,weight_rule=RULE,service_mode_weight_conservation=conservation,
        unchanged_S_roles=[0,2,3],existing_S_features_and_order_exact=True,
        U_train_admission_sha256=base.SHA(ROOT/plan['paths']['train_manifest'])))
    new_receipt=dict(status='matched_instagram_support_features_prepared',seed=seed,
        feature_file_sha256=base.SHA(folder/'features.npz'),input_manifest_sha256=base.SHA(folder/'input_manifest.json'),
        feature_array_sha256=base.ARRAY_SHA(features,'<f4'),labels_sha256=base.ARRAY_SHA(y,'<i8'),
        multiplicity_float64_sha256=base.ARRAY_SHA(multiplicity,'<f8'),group_sha256=base.ARRAY_SHA(group,'<i8'),
        extractor_state_sha256=initial_sha,A_checkpoint_sha256=info['checkpoint_sha256'],extractor_state_unchanged=True,
        classifier_input_reconstruction_max_abs_error=error,new_feature_forward_rows=4,new_feature_forward_batches=1,
        reused_feature_rows=len(old_rows),source_target_file_bytes_exact_S=True,new_target_forwards=0,
        source_targets_sha256=base.SHA(folder/'source_targets.npz'),S_feature_file_sha256=receipt['feature_file_sha256'],
        S_input_manifest_sha256=receipt['input_manifest_sha256'],unchanged_S_roles=[0,2,3],
        existing_S_features_labels_and_order_exact=True,service_mode_weight_conservation=conservation,
        unchanged_non_instagram_row_weights=True,old_instagram_weight_scale=.5,
        new_U_only_isolation=manifest['novelty_check'],
        development_forward_rows=0,calibration_fits=0,shape=list(features.shape))
    base.write(folder/'feature_receipt.json',new_receipt)
    s_result=base.READ(ROOT/entry['S_result']);verify(entry['S_result'],saved['result_sha256']);verify(entry['S_head'],s_result['terminal_head_sha256'])
    s_head=torch.load(ROOT/entry['S_head'],map_location='cpu',weights_only=True)
    a_head={name:initial['backbone.classifier.'+name].double().clone() for name in ['weight','bias']}
    data=dict(features=torch.from_numpy(features).double(),y=torch.from_numpy(y),multiplicity=torch.from_numpy(multiplicity),
        group=torch.from_numpy(group),rows=rows,a_head=a_head,receipt=new_receipt)
    assert not torch.is_inference(data['features'])
    return data,torch.from_numpy(targets['target_logp'].copy()),s_head


def prepare_plan():
    paths=dict(design=str((HERE/'design.json').relative_to(ROOT)),fitter=str(Path(__file__).relative_to(ROOT)),
        preparer=str((HERE/'prepare_cloud_training.py').relative_to(ROOT)),
        train_manifest=str((HERE/'admitted_data/input_manifest.json').relative_to(ROOT)),
        train_inputs=str((HERE/'admitted_data/inputs.npz').relative_to(ROOT)),admission=str((HERE/'admission.json').relative_to(ROOT)),
        protocol='experiments/2026-10-03_input_contract/frozen_protocol.json',
        S_plan='experiments/2026-10-04_native_known_coverage/training_plan.json',
        S_summary='experiments/2026-10-04_native_known_coverage/runs/summary.json',S_fitter=str(S_PATH.relative_to(ROOT)))
    final=(ROOT/paths['design']).is_file()
    design=base.READ(ROOT/paths['design'] if final else HERE/'design.draft.json')
    sp=base.READ(ROOT/paths['S_plan'])
    assert design['training']['optimizer']==sp['optimizer'] and design['training']['role_weights']==sp['role_weights']==S.ROLE_WEIGHTS
    assert design['training']['consistency']==sp['consistency']==S.CONSISTENCY
    files=set(paths.values());per_seed={}
    for seed in [42,43,44]:
        folder=HERE.parent/f'2026-10-04_native_known_coverage/runs/seed{seed}'
        entry=dict(initial_model=sp['per_seed'][str(seed)]['initial_model'],config=sp['per_seed'][str(seed)]['config'])
        for key,name in [('S_features','features.npz'),('S_manifest','input_manifest.json'),('S_feature_receipt','feature_receipt.json'),
            ('S_targets','source_targets.npz'),('S_summary','summary.json'),('S_register','fit_register.json'),('S_result','result.json'),('S_head','terminal_head.pt')]:
            entry[key]=str((folder/name).relative_to(ROOT));files.add(entry[key])
        files.add(entry['initial_model']['checkpoint_path']);per_seed[str(seed)]=entry
    if (ROOT/paths['train_manifest']).is_file():
        manifest=base.READ(ROOT/paths['train_manifest']);files.update(manifest['source_sha256'])
        assert final and manifest['design_sha256']==base.SHA(ROOT/paths['design'])
    for module in list(sys.modules.values())+[S,S.L]:
        filename=getattr(module,'__file__',None)
        if filename:
            path=Path(filename).resolve()
            if path.is_file() and path.suffix=='.py' and path.is_relative_to(ROOT) and '.venv' not in path.parts:files.add(str(path.relative_to(ROOT)))
    pending=sorted(path for path in files if not (ROOT/path).is_file())
    plan=dict(status='draft_pending_design_or_training_admission' if pending else 'draft_ready_for_training_registration',created_utc=base.NOW(),
        seeds=[42,43,44],arm='U',output_dir='runs',paths=paths,per_seed=per_seed,optimizer=sp['optimizer'],role_weights=S.ROLE_WEIGHTS,
        consistency=S.CONSISTENCY,weight_rule=RULE,
        lbfgs_step_source_sha256=hashlib.sha256(inspect.getsource(torch.optim.LBFGS.step).encode()).hexdigest(),
        objective_source_sha256=hashlib.sha256(inspect.getsource(objective).encode()).hexdigest(),
        runtime=sp['runtime'],pending_paths=pending,sources_sha256={path:base.SHA(ROOT/path) for path in sorted(files) if (ROOT/path).is_file()},
        expected_new_head_fits=3,expected_new_feature_forward_rows=12,expected_new_feature_forward_batches=3,
        expected_development_forward_rows=0,expected_calibration_fits=0,
        matched_control='Immutable S; original A initialization, same objective/optimizer and exact service-mode totals',
        registration_instructions='Freeze final design, require all4 new TRAIN admissions with duplicate exclusion, regenerate this draft, then register training_plan.json before feature/model/optimizer execution')
    base.write(HERE/'training_plan.draft.json',plan)
    print(json.dumps(dict(status=plan['status'],pending_paths=pending,sources=len(plan['sources_sha256']))))


def main(plan_path):
    plan_path=plan_path.resolve();plan=base.READ(plan_path)
    assert plan['status']=='registered_before_training' and not plan['pending_paths'] and plan['seeds']==[42,43,44]
    assert plan['output_dir']=='runs' and ROOT/plan['paths']['fitter']==Path(__file__).resolve()
    original.verify_sources(plan)
    design=base.READ(ROOT/plan['paths']['design']);sp=base.READ(ROOT/plan['paths']['S_plan'])
    assert design['status']=='registered_before_any_U_capture_or_fit'
    assert plan['optimizer']==sp['optimizer']==design['training']['optimizer']
    assert plan['role_weights']==S.ROLE_WEIGHTS==design['training']['role_weights']
    assert plan['consistency']==S.CONSISTENCY==design['training']['consistency'] and plan['weight_rule']==RULE
    assert design['training']['native_total_effective_weight']==1600
    assert plan['lbfgs_step_source_sha256']==hashlib.sha256(inspect.getsource(torch.optim.LBFGS.step).encode()).hexdigest()
    assert plan['objective_source_sha256']==hashlib.sha256(inspect.getsource(objective).encode()).hexdigest()
    manifest=base.READ(ROOT/plan['paths']['train_manifest'])
    assert manifest==base.READ(ROOT/plan['paths']['admission']) and manifest['status']=='cloud_training_admission_frozen'
    assert manifest['design_sha256']==base.SHA(ROOT/plan['paths']['design']) and manifest['admission_frozen_before_training']
    assert manifest['input_count']==manifest['registered_sessions']==4 and manifest['full_cohort_complete']
    assert manifest['training_eligible'] and manifest['required_admitted']==4
    assert not manifest['model_inference_performed'] and manifest['new_model_forwards']==0
    isolation=manifest['novelty_check']
    assert isolation['applies_only_to_new_U_admission'] and isolation['previous_S_training_reuse_remains_intentional']
    for field in ['admitted_capture_ids_disjoint','admitted_original_pcaps_disjoint','admitted_raw500_tensors_disjoint','all_U_raw500_tensors_unique']:
        assert isolation[field]
    assert not isolation['duplicate_U_capture_ids'] and not isolation['prior_raw500_overlap_sessions']
    assert len({row['original_pcap_sha256'] for row in manifest['rows']})==4
    for field in ['capture_session_ids_disjoint','original_pcaps_disjoint','no_preflight_substitution','no_development_substitution']:
        assert manifest['preflight_leakage_check'][field]
    assert datetime.fromisoformat(manifest['completed_utc'])<=datetime.fromisoformat(plan['registered_utc'])<=datetime.now(timezone.utc)
    for path,digest in manifest['source_sha256'].items():assert plan['sources_sha256'][path]==digest
    assert base.SHA(ROOT/plan['paths']['train_inputs'])==manifest['inputs_sha256']
    saved=arrays(ROOT/plan['paths']['train_inputs']);raw=saved['X']
    assert raw.dtype==np.int32 and raw.shape==(4,3,30) and base.ARRAY_SHA(raw,'<i4')==manifest['raw500_array_sha256']
    assert np.array_equal(saved['y'],[row['y'] for row in manifest['rows']])
    assert len({base.ARRAY_SHA(row,'<i4') for row in raw})==4
    protocol=base.READ(ROOT/plan['paths']['protocol']);classes=protocol['class_order']
    base.r.runner.legacy.CLASSES=classes;base.teacher.legacy.CLASSES=classes
    assert manifest['class_order']==classes and len(classes)==20
    cases={row['id']:row for row in design['sessions']}
    for i,row in enumerate(manifest['rows']):
        case=cases[row['capture_id']]
        assert row['split']=='train' and row['capture_id'].startswith('U_training_') and row['known']
        assert all(row[field]==case[field] for field in ['service','mode','repetition','order'])
        assert row['y']==classes.index('instagram') and row['service']=='instagram'
        assert base.SHA(ROOT/row['source_npy'])==row['input_sha256'] and np.array_equal(raw[i],np.load(ROOT/row['source_npy'],allow_pickle=False))
    assert len({row['capture_id'] for row in manifest['rows']})==4
    output=HERE/'runs';output.mkdir(exist_ok=False);summaries={}
    for seed in plan['seeds']:
        folder=output/f'seed{seed}';folder.mkdir();data,targets,s_head=prepare_seed(plan,seed,folder,manifest,raw)
        entry=plan['per_seed'][str(seed)]
        identity=dict(plan_sha256=base.SHA(plan_path),fitter_sha256=base.SHA(Path(__file__)),design_sha256=base.SHA(ROOT/plan['paths']['design']),
            S_plan_sha256=base.SHA(ROOT/plan['paths']['S_plan']),S_summary_sha256=base.SHA(ROOT/plan['paths']['S_summary']),
            S_terminal_head_sha256=base.SHA(ROOT/entry['S_head']),A_checkpoint_sha256=entry['initial_model']['checkpoint_sha256'],
            feature_file_sha256=base.SHA(folder/'features.npz'),feature_receipt_sha256=base.SHA(folder/'feature_receipt.json'),
            input_manifest_sha256=base.SHA(folder/'input_manifest.json'),source_targets_sha256=base.SHA(folder/'source_targets.npz'),
            train_admission_sha256=base.SHA(ROOT/plan['paths']['train_manifest']))
        base.write(folder/'fit_register.json',dict(status='registered_before_optimizer_execution',registered_utc=base.NOW(),
            identity=identity,settings=plan['optimizer'],consistency=S.CONSISTENCY,role_weights=S.ROLE_WEIGHTS,weight_rule=RULE,
            feature_receipt=data['receipt'],source_target_unique_rows=100000,targets_detached=True))
        # The immutable S solver supplies the same objective, stopping and A initialization.
        result=S.solve(folder,data,plan['optimizer'],seed,targets,s_head)
        rename={'A':'A','L':'S','S':'U'}
        for field in ['comparisons','parameter_changes_from_A']:
            result[field]={rename[key]:value for key,value in result[field].items()}
        result.update(subtype='matched_instagram_support_frozen_head',
            interpretation='U changes Instagram support within fixed S native service-mode masses; terminal cap is not convergence',
            S_terminal_head_sha256=identity['S_terminal_head_sha256'],service_mode_weight_conservation=data['receipt']['service_mode_weight_conservation'])
        base.write(folder/'result.json',result)
        summary=dict(status=result['status'],seed=seed,identity=identity,feature_receipt=data['receipt'],stop=result['stop'],
            result_path=str((folder/'result.json').relative_to(ROOT)),result_sha256=base.SHA(folder/'result.json'),
            fit_register_sha256=base.SHA(folder/'fit_register.json'),new_head_fits=1,new_parameter_fits=1,new_neural_fits=1,
            new_feature_forward_rows=4,new_feature_forward_batches=1,development_forward_rows=0,calibration_fits=0)
        base.write(folder/'summary.json',summary);summaries[str(seed)]=summary
        base.write(output/'progress.json',dict(completed_seeds=list(summaries),updated_utc=base.NOW()))
        del data,targets,s_head;gc.collect()
    original.verify_sources(plan)
    base.write(output/'summary.json',dict(status='training_only_solves_terminal',completed_utc=base.NOW(),seeds=summaries,
        plan_sha256=base.SHA(plan_path),fitter_sha256=base.SHA(Path(__file__)),subtype='matched_instagram_support_frozen_head',
        new_head_fits=3,new_parameter_fits=3,new_neural_fits=3,new_feature_forward_rows=12,new_feature_forward_batches=3,
        development_forward_rows=0,source_reference_forward_rows=0,calibration_fits=0,gate_readouts=0,
        service_mode_weights_preserved=True,policy_adopted=False,final_test_opened=False,sources_unchanged=True))


def self_check():
    rows=[dict(group=role,y=0 if role<2 else -1) for role in [0,0,2,2,3,3]]
    rows += [dict(group=1,y=7 if service=='instagram' else 1,service=service,mode=mode) for service in S.SERVICES for mode in RULE['modes']]
    counts=np.asarray([50000,50000,2400,2400,800,800]+[1600/12]*12,np.float64)
    new=[dict(service='instagram',mode=mode,group=1,y=7) for mode in RULE['modes'] for _ in range(2)]
    weights,proof=reweight(rows,counts,new)
    assert proof['all_preserved'] and proof['unchanged_non_instagram_row_weights']
    rng=np.random.default_rng(4);features=torch.tensor(rng.normal(size=(len(rows),448)),dtype=torch.float64)
    y=torch.tensor([row['y'] for row in rows]);group=torch.tensor([row['group'] for row in rows])
    w=torch.tensor(rng.normal(size=(20,448))*.01,dtype=torch.float64,requires_grad=True);b=torch.zeros(20,dtype=torch.float64,requires_grad=True)
    target=F.log_softmax(F.linear(features[:2],w,b)/2,dim=1).detach()
    loss=objective(features,y,torch.from_numpy(counts),group,w,b,target)[0];grad=torch.autograd.grad(loss,(w,b))
    zero,_=reweight(rows,counts,[])
    check=objective(features,y,torch.from_numpy(zero),group,w,b,target)[0];zgrad=torch.autograd.grad(check,(w,b))
    assert loss==check and all(torch.equal(a,b) for a,b in zip(grad,zgrad))
    indices=[next(i for i,row in enumerate(rows) if row.get('service')=='instagram' and row.get('mode')==newrow['mode']) for newrow in new]
    expanded=objective(torch.cat([features,features[indices]]),torch.cat([y,y[indices]]),torch.from_numpy(weights),torch.cat([group,group[indices]]),w,b,target)[0]
    egrad=torch.autograd.grad(expanded,(w,b))
    loss_error=abs(float(expanded.detach()-loss.detach()));grad_error=max(float((a-b).abs().max()) for a,b in zip(grad,egrad))
    assert loss_error<1e-12 and grad_error<1e-12
    print(json.dumps(dict(zero_addition_loss_gradient_exact=True,matched_identical_support_loss_error=loss_error,
        matched_identical_support_gradient_error=grad_error,all_12_cell_weights_preserved=True,new_model_loads=0,new_forwards=0,new_fits=0)))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);action=parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--prepare-plan',action='store_true');action.add_argument('--execute',action='store_true');action.add_argument('--self-check',action='store_true')
    parser.add_argument('--plan',type=Path,default=HERE/'training_plan.json');args=parser.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    with torch.backends.nnpack.flags(enabled=False):
        if args.prepare_plan:prepare_plan()
        elif args.self_check:self_check()
        else:main(args.plan)
