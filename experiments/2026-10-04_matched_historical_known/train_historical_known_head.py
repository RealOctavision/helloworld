"""Z: replace 4000 known TRAIN slots and matching frozen-A targets; keep Y OE/native."""
from pathlib import Path
import argparse
import copy
import gc
import hashlib
import importlib.util
import inspect
import json
import sys
import numpy as np
import torch
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
YHOME=HERE.parent/'2026-10-04_matched_historical_oe'
YPATH=YHOME/'train_historical_head.py'
spec=importlib.util.spec_from_file_location('Z_immutable_Y_fit',YPATH)
Y=importlib.util.module_from_spec(spec);spec.loader.exec_module(Y)
S,base,original,arrays,objective=Y.S,Y.base,Y.original,Y.arrays,Y.objective
REL=lambda p:str(Path(p).resolve().relative_to(ROOT))
RULE=dict(known_rows=100000,known_rows_per_class=5000,replaced_known_rows=4000,replaced_per_class=200,
    replacement_SIZE_augmented_per_class=50,replacement_clean_per_class=150,unchanged_known_rows=96000,
    unchanged_Y_roles=[1,2,3],feature_batch=64,temperature=2.,
    target_arithmetic='Float64 F.linear(captured FP32 A features cast Float64, original A head cast Float64), then log_softmax(logits/2)',
    replacement='Replace feature and its A_logits/target_logp at mapped group0 positions together; preserve96000 other feature/target rows byte-exact',
    crop='Admission input already includes original slot SIZE transformation and raw500 crop; clip once only, never recrop or rescale')


def admission_seed(plan,seed):
    admission=base.READ(ROOT/plan['paths']['admission']);entry=plan['per_seed'][str(seed)]
    manifest=base.READ(ROOT/entry['train_manifest']);receipt=admission['per_seed'][str(seed)]
    assert admission['status']==manifest['status']=='admitted'
    for field in ['training_eligible','quota_complete','historical_novelty_passed']:assert admission[field] and manifest[field]
    assert base.SHA(ROOT/entry['train_manifest'])==receipt['input_manifest_sha256']
    assert base.SHA(ROOT/entry['train_inputs'])==receipt['inputs_sha256']==manifest['inputs_sha256']
    assert receipt['inputs_path']==entry['train_inputs'] and receipt['input_manifest_path']==entry['train_manifest']
    assert base.SHA(ROOT/plan['paths']['admission_plan'])==admission['admission_plan_sha256']==manifest['admission_plan_sha256']
    assert base.SHA(ROOT/admission['design_basis_path'])==admission['design_sha256']==manifest['design_sha256']
    assert base.READ(ROOT/admission['design_basis_path'])['selection']==base.READ(ROOT/plan['paths']['design'])['selection']
    assert admission['sources_sha256']==manifest['sources_sha256']
    preservation=receipt['input_preservation'];assert preservation==manifest['input_preservation']
    assert admission['same_selected_IDs_all_seeds'] and admission['input_preservation_passed']
    assert preservation['unchanged_rows']==96000 and preservation['full_mask_count']==25000
    for flag in ['unchanged_augmented_raw_exact','unchanged_raw500_exact','unchanged_normalized_exact','full_mask_exact','full_factors_exact','full_labels_exact','full_mixture_reconstruction_matches_selected','base_and_actual_internal_unique']:assert preservation[flag]
    assert preservation['class_counts']==[5000]*20 and preservation['replaced_per_class']==[200]*20
    assert preservation['replaced_masked_per_class']==[50]*20 and preservation['replaced_unmasked_per_class']==[150]*20
    data=arrays(ROOT/entry['train_inputs']);rows=manifest['rows'];raw=data['X']
    assert raw.shape==(4000,3,30) and raw.dtype==np.int32 and len(rows)==4000
    assert base.ARRAY_SHA(raw,'<i4')==manifest['raw500_array_sha256']
    normalized=np.ascontiguousarray(base.r.runner.clip(raw),dtype=np.float32)
    assert base.ARRAY_SHA(normalized,'<f4')==manifest['normalized_array_sha256']
    indices=data['input_index'];assert indices.dtype==np.int64 and len(np.unique(indices))==4000 and np.all(np.diff(indices)>0)
    assert base.ARRAY_SHA(indices,'<i8')==preservation['selected_indices_sha256']
    assert base.ARRAY_SHA(np.setdiff1d(np.arange(100000),indices),'<i8')==preservation['unchanged_indices_sha256']
    assert set(map(int,data['source_id']))==set(admission['common_selected_source_ids']) and len(np.unique(data['source_id']))==4000
    assert np.all((indices>=0)&(indices<100000)) and np.array_equal(np.bincount(data['y'],minlength=20),np.full(20,200))
    assert data['size_augmented'].dtype==bool and data['size_factor'].dtype==np.float32
    source=base.READ(ROOT/plan['paths']['source_manifest']);classes=base.READ(ROOT/plan['paths']['protocol'])['class_order']
    assert source['classes']==classes and len(source['codes'])==20
    for label in range(20):
        mask=data['y']==label;assert int(data['size_augmented'][mask].sum())==50
        assert np.all(data['app'][mask]==source['codes'][label])
    for i,row in enumerate(rows):
        assert row['input_index']==int(indices[i]) and row['split']=='train' and row['y']==int(data['y'][i])
        assert row['source_kind']=='historical' and row['known'] and row['source_file_sha256']==plan['sources_sha256'][row['source_path']]
        assert row['app']==int(data['app'][i]) and row['source_id']==int(data['source_id'][i]) and row['date']==str(data['date'][i])
        assert row['size_augmented']==bool(data['size_augmented'][i]) and np.float32(row['size_factor'])==data['size_factor'][i]
        assert row['raw500_sha256']==base.ARRAY_SHA(raw[i],'<i4') and row['normalized_input_sha256']==base.ARRAY_SHA(normalized[i],'<f4')
    return admission,manifest,data,normalized


def known_position_map(group,rows,replaced_indices):
    positions=np.flatnonzero(group==0);indices=np.asarray([rows[i]['input_index'] for i in positions],np.int64)
    assert len(positions)==100000 and np.array_equal(np.sort(indices),np.arange(100000))
    lookup={int(index):i for i,index in enumerate(indices)}
    target_positions=np.asarray([lookup[int(index)] for index in replaced_indices],np.int64)
    feature_positions=positions[target_positions]
    keep=np.ones(100000,bool);keep[target_positions]=False;assert keep.sum()==96000
    return positions,indices,target_positions,feature_positions,keep


def prepare_seed(plan,seed,folder,admission,manifest,replacement,normalized):
    entry=plan['per_seed'][str(seed)];get=lambda key:ROOT/entry[key]
    total=base.READ(ROOT/plan['paths']['Y_summary']);saved=base.READ(get('Y_summary'));yr=base.READ(get('Y_feature_receipt'));register=base.READ(get('Y_register'))
    assert total['plan_sha256']==base.SHA(ROOT/plan['paths']['Y_plan']) and total['fitter_sha256']==base.SHA(YPATH)
    assert saved==total['seeds'][str(seed)] and saved['status']=='terminal_iterate_recorded'
    assert base.SHA(get('Y_register'))==saved['fit_register_sha256'] and register['identity']==saved['identity']
    assert yr==saved['feature_receipt']==register['feature_receipt'] and yr['extractor_state_unchanged']
    assert base.SHA(get('Y_feature_receipt'))==saved['identity']['feature_receipt_sha256']
    assert base.SHA(get('Y_features'))==yr['feature_file_sha256'] and base.SHA(get('Y_manifest'))==yr['input_manifest_sha256']
    old=arrays(get('Y_features'));oldrows=base.READ(get('Y_manifest'))['rows']
    for field,dtype,key in [('features','<f4','feature_array_sha256'),('y','<i8','labels_sha256'),('multiplicity','<f8','multiplicity_float64_sha256'),('group','<i8','group_sha256')]:assert base.ARRAY_SHA(old[field],dtype)==yr[key]
    assert old['features'].shape==(110070,448) and old['features'].dtype==np.float32 and all(r['split']=='train' for r in oldrows)
    known,order,target_pos,feature_pos,keep=known_position_map(old['group'],oldrows,replacement['input_index'])
    assert np.array_equal(old['y'][feature_pos],replacement['y']) and (old['multiplicity'][known]==1).all()
    assert np.array_equal(np.bincount(old['y'][known],minlength=20),np.full(20,5000))
    canonical_labels=np.empty(100000,np.int64);canonical_labels[order]=old['y'][known]
    assert base.ARRAY_SHA(canonical_labels,'<i8')==manifest['input_preservation']['full_labels_sha256']
    for position,row in zip(feature_pos,manifest['rows']):
        assert oldrows[position]['source_id']==row['original_source_id'] and oldrows[position]['source_path']==row['original_source_path']
    targets=arrays(get('Y_targets'));assert base.SHA(get('Y_targets'))==yr['source_targets_sha256']==saved['identity']['source_targets_sha256']
    assert set(targets)=={'A_logits','target_logp'} and all(v.shape==(100000,20) and v.dtype==np.float64 for v in targets.values())
    assert yr['source_target_file_bytes_exact_U']
    initial=torch.load(ROOT/entry['initial_model']['checkpoint_path'],map_location='cpu',weights_only=True)
    initial_sha=base.state_digest(initial);assert initial_sha==yr['extractor_state_sha256'] and entry['initial_model']['checkpoint_sha256']==yr['A_checkpoint_sha256']
    a_head={name:initial['backbone.classifier.'+name].double().clone() for name in ['weight','bias']}
    model=base.teacher.make_model(entry['config']);model.load_state_dict(initial,strict=True);model.eval().requires_grad_(False)
    captured=[];hook=model.backbone.classifier.register_forward_pre_hook(lambda module,args:captured.append(args[0].detach().clone()))
    new_features=np.empty((4000,448),np.float32);error=0.;batches=0
    try:
        with torch.inference_mode():
            for offset in range(0,4000,64):
                captured.clear();logits=model(torch.from_numpy(normalized[offset:offset+64]));feature=captured[0]
                assert len(captured)==1 and feature.shape==(len(logits),448) and torch.isfinite(feature).all()
                reconstructed=F.linear(feature,initial['backbone.classifier.weight'],initial['backbone.classifier.bias'])
                error=max(error,float((reconstructed-logits).abs().max()));assert error<=1e-6
                new_features[offset:offset+len(logits)]=feature.numpy();batches+=1
    finally:hook.remove()
    assert batches==63 and base.state_digest(model.state_dict())==initial_sha;del model,initial
    # Match the immutable L/Y target arithmetic; no additional encoder/model forward.
    with torch.no_grad():
        new_A_logits=F.linear(torch.from_numpy(new_features).double(),a_head['weight'],a_head['bias'])
        new_target_logp=F.log_softmax(new_A_logits/2.,dim=1)
    assert new_A_logits.dtype==new_target_logp.dtype==torch.float64 and torch.isfinite(new_target_logp).all()
    data={key:value.copy() for key,value in old.items()};data['features'][feature_pos]=new_features
    updated_targets={key:value.copy() for key,value in targets.items()}
    updated_targets['A_logits'][target_pos]=new_A_logits.numpy();updated_targets['target_logp'][target_pos]=new_target_logp.numpy()
    assert np.array_equal(data['features'][known[keep]],old['features'][known[keep]])
    for key in targets:assert np.array_equal(updated_targets[key][keep],targets[key][keep])
    assert np.array_equal(data['y'],old['y']) and np.array_equal(data['group'],old['group']) and np.array_equal(data['multiplicity'],old['multiplicity'])
    rows=copy.deepcopy(oldrows)
    for i,position in enumerate(feature_pos):
        prior=rows[position];row=copy.deepcopy(manifest['rows'][i])
        assert prior['input_index']==row['input_index'] and prior['y']==row['y']
        rows[position]=dict(row,id=prior['id'],historical_id=row['id'],group=0,group_name='source_known',multiplicity=1.,known=True,
            class_name=prior['class_name'],replaced_Y_source_id=prior['source_id'],replaced_Y_source_path=prior['source_path'],replaced_Y_source_file_row=prior['source_file_row'])
    assert [rows[i] for i in known[keep]]==[oldrows[i] for i in known[keep]]
    proofs={}
    for role in [1,2,3]:
        mask=old['group']==role
        assert all(np.array_equal(data[key][mask],old[key][mask]) for key in data)
        assert [r for r in rows if r['group']==role]==[r for r in oldrows if r['group']==role]
        proofs[str(role)]=dict(rows=int(mask.sum()),weight=float(data['multiplicity'][mask].sum()),features_labels_weights_metadata_and_order_exact=True,
            feature_sha256=base.ARRAY_SHA(data['features'][mask],'<f4'),multiplicity_sha256=base.ARRAY_SHA(data['multiplicity'][mask],'<f8'))
    np.savez_compressed(folder/'features.npz',**data);np.savez_compressed(folder/'source_targets.npz',**updated_targets)
    base.write(folder/'input_manifest.json',dict(rows=rows,known_replacement_rule=RULE,unchanged_Y_roles=[1,2,3],
        replacement_source_indices=replacement['input_index'].tolist(),replacement_group0_positions=target_pos.tolist()))
    unchanged=dict(rows=96000,features_exact=True,A_logits_exact=True,target_logp_exact=True,metadata_exact=True,
        feature_sha256=base.ARRAY_SHA(data['features'][known[keep]],'<f4'),A_logits_sha256=base.ARRAY_SHA(updated_targets['A_logits'][keep],'<f8'),
        target_logp_sha256=base.ARRAY_SHA(updated_targets['target_logp'][keep],'<f8'))
    receipt=dict(status='historical_known_features_and_targets_prepared',seed=seed,source_known_rows=100000,replaced_known_rows=4000,unchanged_known_rows=96000,
        known_class_counts=np.bincount(data['y'][known],minlength=20).tolist(),replacement_class_counts=np.bincount(replacement['y'],minlength=20).tolist(),
        replacement_augmented_per_class=[int(replacement['size_augmented'][replacement['y']==i].sum()) for i in range(20)],
        replacement_clean_per_class=[int((~replacement['size_augmented'][replacement['y']==i]).sum()) for i in range(20)],
        replacement_positions_sha256=base.ARRAY_SHA(replacement['input_index'],'<i8'),known_cache_input_order_sha256=base.ARRAY_SHA(order,'<i8'),
        canonical_known_cache_order=bool(np.array_equal(order,np.arange(100000))),explicit_input_index_to_group0_mapping=True,
        unchanged_known=unchanged,unchanged_Y_roles=proofs,all_rows_TRAIN=True,labels_weights_and_group_order_unchanged=True,
        admission_sha256=base.SHA(ROOT/plan['paths']['admission']),admitted_inputs_sha256=base.SHA(ROOT/entry['train_inputs']),
        admitted_manifest_sha256=base.SHA(ROOT/entry['train_manifest']),admission_preservation_proof=manifest['input_preservation'],
        Y_feature_file_sha256=base.SHA(get('Y_features')),Y_source_targets_sha256=base.SHA(get('Y_targets')),
        feature_file_sha256=base.SHA(folder/'features.npz'),input_manifest_sha256=base.SHA(folder/'input_manifest.json'),source_targets_sha256=base.SHA(folder/'source_targets.npz'),
        extractor_state_sha256=initial_sha,A_checkpoint_sha256=entry['initial_model']['checkpoint_sha256'],extractor_state_unchanged=True,
        classifier_input_reconstruction_max_abs_error=error,new_feature_forward_rows=4000,new_feature_forward_batches=63,new_A_target_rows=4000,
        feature_and_target_forward_shared=True,target_only_forward_rows=0,target_only_forward_batches=0,
        target_precision='float64',target_temperature=2.,target_formula=RULE['target_arithmetic'],new_target_rows_mapped_to_same_replaced_features=True,
        raw500_not_recropped_or_rescaled=True,clip_applied_once_to_admitted_inputs=True,development_forward_rows=0,calibration_fits=0,shape=list(data['features'].shape))
    for field,dtype,key in [('features','<f4','feature_array_sha256'),('y','<i8','labels_sha256'),('multiplicity','<f8','multiplicity_float64_sha256'),('group','<i8','group_sha256')]:receipt[key]=base.ARRAY_SHA(data[field],dtype)
    base.write(folder/'feature_receipt.json',receipt)
    result=base.READ(get('Y_result'));assert base.SHA(get('Y_result'))==saved['result_sha256'] and base.SHA(get('Y_head'))==result['terminal_head_sha256']
    y_head=torch.load(get('Y_head'),map_location='cpu',weights_only=True)
    data={key:torch.from_numpy(value).double() if key in ['features','multiplicity'] else torch.from_numpy(value) for key,value in data.items()}
    data.update(rows=rows,a_head=a_head,receipt=receipt)
    return data,torch.from_numpy(updated_targets['target_logp']),y_head


def prepare_plan():
    yp=base.READ(YHOME/'training_plan.json')
    paths=dict(design=REL(HERE/'design.json'),fitter=REL(__file__),preparer=REL(HERE/'prepare_training_inputs.py'),
        admission=REL(HERE/'admission.json'),admission_plan=REL(HERE/'admission_plan.json'),Y_plan=REL(YHOME/'training_plan.json'),
        Y_summary=REL(YHOME/'runs/summary.json'),Y_fitter=REL(YPATH),S_solver=REL(Path(S.__file__)),protocol=yp['paths']['protocol'],source_manifest=yp['paths']['source_manifest'])
    final=(ROOT/paths['design']).is_file();design_path=ROOT/paths['design'] if final else HERE/'design.draft.json';design=base.READ(design_path)
    files=set(paths.values())|{REL(design_path),design['candidate_pool']};per_seed={}
    for seed in [42,43,44]:
        e=dict(initial_model=yp['per_seed'][str(seed)]['initial_model'],config=yp['per_seed'][str(seed)]['config'])
        for key,name in [('Y_features','features.npz'),('Y_manifest','input_manifest.json'),('Y_feature_receipt','feature_receipt.json'),
            ('Y_summary','summary.json'),('Y_register','fit_register.json'),('Y_targets','source_targets.npz'),('Y_result','result.json'),('Y_head','terminal_head.pt')]:
            e[key]=REL(YHOME/f'runs/seed{seed}/{name}');files.add(e[key])
        for key,name in [('train_inputs','inputs.npz'),('train_manifest','input_manifest.json')]:e[key]=REL(HERE/f'admitted_data/seed{seed}/{name}');files.add(e[key])
        files.add(e['initial_model']['checkpoint_path']);per_seed[str(seed)]=e
    if (ROOT/paths['admission']).is_file():
        admission=base.READ(ROOT/paths['admission']);files.update(admission['sources_sha256']);files.add(admission['design_basis_path'])
    for module in list(sys.modules.values())+[Y,S,S.L]:
        filename=getattr(module,'__file__',None)
        if filename:
            path=Path(filename).resolve()
            if path.is_file() and path.suffix=='.py' and path.is_relative_to(ROOT) and '.venv' not in path.parts:files.add(REL(path))
    pending=sorted(p for p in files if not (ROOT/p).is_file());sources={p:base.SHA(ROOT/p) for p in sorted(files) if (ROOT/p).is_file()}
    for path,digest in design['sources_sha256'].items():assert base.SHA(ROOT/path)==digest;sources[path]=digest
    assert base.SHA(ROOT/design['candidate_pool'])==design['candidate_pool_sha256']
    plan=dict(status='draft_pending_design_or_admission' if pending else 'draft_ready_for_training_registration',created_utc=base.NOW(),
        seeds=[42,43,44],arm='Z',output_dir='runs',paths=paths,per_seed=per_seed,sources_sha256=sources,pending_paths=pending,
        optimizer=yp['optimizer'],role_weights=yp['role_weights'],consistency=yp['consistency'],replacement_rule=RULE,runtime=dict(yp['runtime'],feature_batch=64),
        objective_source_sha256=hashlib.sha256(inspect.getsource(objective).encode()).hexdigest(),lbfgs_step_source_sha256=hashlib.sha256(inspect.getsource(torch.optim.LBFGS.step).encode()).hexdigest(),
        expected_new_head_fits=3,expected_new_feature_forward_rows=12000,expected_new_feature_forward_batches=189,
        expected_new_A_target_rows=12000,feature_and_target_forward_shared=True,expected_target_only_forward_rows=0,expected_target_only_forward_batches=0,
        expected_new_captures=0,expected_calibration_fits=0,matched_reference='Exact Y nonreplaced known96k, sourceoutside10k and native46/24; known4000 feature/target replacements together',
        registration_instructions='Root reviews final design/admission, regenerate this draft, then register training_plan.json before model load or any features, targets or fit')
    if not pending:
        original.verify_sources(plan)
        for seed in plan['seeds']:admission_seed(plan,seed)
        for path,digest in base.READ(ROOT/paths['admission'])['sources_sha256'].items():assert sources[path]==digest
    base.write(HERE/'training_plan.draft.json',plan)
    print(json.dumps(dict(status=plan['status'],pending_paths=pending,sources=len(sources),new_feature_rows=12000,new_feature_batches=189,new_A_target_rows=12000,target_only_forwards=0)),flush=True)


def execute(plan_path):
    plan=base.READ(plan_path);assert plan['status']=='registered_before_training' and not plan['pending_paths'] and plan['seeds']==[42,43,44]
    assert ROOT/plan['paths']['fitter']==Path(__file__).resolve() and plan['output_dir']=='runs'
    original.verify_sources(plan);design=base.READ(ROOT/plan['paths']['design']);yp=base.READ(ROOT/plan['paths']['Y_plan'])
    assert design['status'].startswith('registered_')
    assert plan['optimizer']==yp['optimizer'] and plan['role_weights']==yp['role_weights']==S.ROLE_WEIGHTS
    assert plan['consistency']==yp['consistency']==S.CONSISTENCY and plan['replacement_rule']==RULE
    assert plan['objective_source_sha256']==hashlib.sha256(inspect.getsource(objective).encode()).hexdigest()
    assert plan['lbfgs_step_source_sha256']==hashlib.sha256(inspect.getsource(torch.optim.LBFGS.step).encode()).hexdigest()
    protocol=base.READ(ROOT/plan['paths']['protocol']);base.r.runner.legacy.CLASSES=protocol['class_order'];base.teacher.legacy.CLASSES=protocol['class_order']
    output=HERE/'runs';output.mkdir(exist_ok=False);summaries={}
    for seed in plan['seeds']:
        admission,manifest,replacement,normalized=admission_seed(plan,seed)
        for path,digest in admission['sources_sha256'].items():assert plan['sources_sha256'][path]==digest
        folder=output/f'seed{seed}';folder.mkdir();entry=plan['per_seed'][str(seed)]
        data,targets,y_head=prepare_seed(plan,seed,folder,admission,manifest,replacement,normalized)
        identity=dict(plan_sha256=base.SHA(plan_path),fitter_sha256=base.SHA(__file__),design_sha256=base.SHA(ROOT/plan['paths']['design']),
            Y_plan_sha256=base.SHA(ROOT/plan['paths']['Y_plan']),Y_summary_sha256=base.SHA(ROOT/plan['paths']['Y_summary']),Y_terminal_head_sha256=base.SHA(ROOT/entry['Y_head']),
            A_checkpoint_sha256=entry['initial_model']['checkpoint_sha256'],feature_file_sha256=base.SHA(folder/'features.npz'),feature_receipt_sha256=base.SHA(folder/'feature_receipt.json'),
            input_manifest_sha256=base.SHA(folder/'input_manifest.json'),source_targets_sha256=base.SHA(folder/'source_targets.npz'),
            admission_sha256=base.SHA(ROOT/plan['paths']['admission']),admitted_inputs_sha256=base.SHA(ROOT/entry['train_inputs']),admitted_manifest_sha256=base.SHA(ROOT/entry['train_manifest']))
        base.write(folder/'fit_register.json',dict(status='registered_before_optimizer_execution',registered_utc=base.NOW(),identity=identity,
            settings=plan['optimizer'],role_weights=S.ROLE_WEIGHTS,consistency=S.CONSISTENCY,replacement_rule=RULE,feature_receipt=data['receipt'],targets_detached=True))
        result=S.solve(folder,data,plan['optimizer'],seed,targets,y_head);rename={'A':'A','L':'Y','S':'Z'}
        for field in ['comparisons','parameter_changes_from_A']:result[field]={rename[k]:v for k,v in result[field].items()}
        result.update(subtype='matched_historical_known_frozen_head',interpretation='Class-count and SIZE-slot matched known historical substitution, exact Y outside/native; cap is not convergence',
            Y_terminal_head_sha256=identity['Y_terminal_head_sha256'],nonreplaced_known_features_and_targets_exact=True)
        base.write(folder/'result.json',result)
        summary=dict(status=result['status'],seed=seed,identity=identity,feature_receipt=data['receipt'],stop=result['stop'],result_path=REL(folder/'result.json'),result_sha256=base.SHA(folder/'result.json'),
            fit_register_sha256=base.SHA(folder/'fit_register.json'),new_head_fits=1,new_parameter_fits=1,new_neural_fits=1,new_feature_forward_rows=4000,new_feature_forward_batches=63,
            new_A_target_rows=4000,feature_and_target_forward_shared=True,target_only_forward_rows=0,target_only_forward_batches=0,development_forward_rows=0,calibration_fits=0)
        base.write(folder/'summary.json',summary);summaries[str(seed)]=summary
        base.write(output/'progress.json',dict(completed_seeds=list(summaries),updated_utc=base.NOW()))
        del data,targets,y_head,replacement,normalized;gc.collect()
    original.verify_sources(plan)
    base.write(output/'summary.json',dict(status='training_only_solves_terminal',completed_utc=base.NOW(),seeds=summaries,plan_sha256=base.SHA(plan_path),fitter_sha256=base.SHA(__file__),
        subtype='matched_historical_known_frozen_head',new_head_fits=3,new_parameter_fits=3,new_neural_fits=3,new_feature_forward_rows=12000,new_feature_forward_batches=189,
        new_A_target_rows=12000,feature_and_target_forward_shared=True,target_only_forward_rows=0,target_only_forward_batches=0,new_captures=0,
        development_forward_rows=0,source_reference_forward_rows=0,calibration_fits=0,gate_readouts=0,unchanged_Y_roles=[1,2,3],
        nonreplaced_known_features_and_targets_exact=True,policy_adopted=False,final_test_opened=False,sources_unchanged=True))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);actions=parser.add_mutually_exclusive_group(required=True)
    actions.add_argument('--prepare-plan',action='store_true');actions.add_argument('--execute',action='store_true');parser.add_argument('--plan',type=Path,default=HERE/'training_plan.json');args=parser.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    with torch.backends.nnpack.flags(enabled=False):
        if args.prepare_plan:prepare_plan()
        else:execute(args.plan.resolve())
