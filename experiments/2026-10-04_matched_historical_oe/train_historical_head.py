"""Y: APP-count/mass matched historical TRAIN OE; reuse immutable X/S solver."""
from pathlib import Path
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
XHOME=HERE.parent/'2026-10-04_matched_source_oe_coverage'
XPATH=XHOME/'train_matched_source_oe_head.py'
spec=importlib.util.spec_from_file_location('Y_immutable_X_fit',XPATH)
X=importlib.util.module_from_spec(spec);spec.loader.exec_module(X)
S,base,original,arrays,objective=X.S,X.base,X.original,X.arrays,X.objective
REL=lambda p:str(Path(p).resolve().relative_to(ROOT))
RULE=dict(source_OE_total_weight=4800.,source_OE_rows=10000,unchanged_X_roles=[0,1,3],
    formula='Each APP count and per-index weight exactly match X; substitute admitted historical rows within APP, retaining remaining January rows',
    APP_mass_atol=1e-9,feature_batch=64,historical_crop='Admission X is already raw500; apply existing clip exactly once; never recrop',
    initialization='Original A classifier, not X terminal head',selection='Sole terminal LBFGS iterate; iteration cap does not establish convergence')


def admission_data(plan):
    manifest=base.READ(ROOT/plan['paths']['train_manifest']);admission=base.READ(ROOT/plan['paths']['admission'])
    assert manifest['status']==admission['status']=='admitted'
    assert base.SHA(ROOT/plan['paths']['train_manifest'])==admission['input_manifest_sha256']
    assert base.SHA(ROOT/plan['paths']['admission_plan'])==manifest['admission_plan_sha256']==admission['admission_plan_sha256']
    for field in ['training_eligible','quota_complete','historical_novelty_passed']:
        assert manifest[field] and admission[field]
    for field in ['design_basis_path','design_sha256','inputs_sha256','raw500_array_sha256','normalized_array_sha256','sources_sha256']:
        assert manifest[field]==admission[field]
    assert manifest['design_sha256']==base.SHA(ROOT/manifest['design_basis_path'])
    assert base.READ(ROOT/manifest['design_basis_path'])['selection']==base.READ(ROOT/plan['paths']['design'])['selection']
    assert base.SHA(ROOT/plan['paths']['train_inputs'])==manifest['inputs_sha256']
    inputs=arrays(ROOT/plan['paths']['train_inputs']);rows=manifest['rows'];raw=inputs['X']
    assert raw.dtype==np.int32 and raw.shape==(10000,3,30) and len(rows)==10000 and (inputs['y']==-1).all()
    assert base.ARRAY_SHA(raw,'<i4')==manifest['raw500_array_sha256']
    normalized=np.ascontiguousarray(base.r.runner.clip(raw),dtype=np.float32)
    assert base.ARRAY_SHA(normalized,'<f4')==manifest['normalized_array_sha256']
    for i,row in enumerate(rows):
        assert row['split']=='train' and row['y']==-1 and row['source_kind'] in ['January','historical']
        assert row['raw500_sha256']==base.ARRAY_SHA(raw[i],'<i4') and row['normalized_input_sha256']==base.ARRAY_SHA(normalized[i],'<f4')
        assert row['source_file_row']==int(inputs['source_file_row'][i]) and row['source_id']==int(inputs['source_id'][i])
        assert row['source_kind']==str(inputs['source_kind'][i]) and row['app']==int(inputs['app'][i]) and row['id']==str(inputs['id'][i])
        assert row['date']==str(inputs['date'][i])
    assert len({row['id'] for row in rows})==10000
    design=base.READ(ROOT/plan['paths']['design']);quota=design['selection']['quotas']
    for code,q in quota.items():
        mask=inputs['app']==int(code)
        assert int(mask.sum())==q['total_rows']
        assert int((mask&(inputs['source_kind']=='historical')).sum())==q['historical_rows']
        assert int((mask&(inputs['source_kind']=='January')).sum())==q['January_rows']
    assert set(np.unique(inputs['app']).tolist())=={int(k) for k in quota}
    hist=np.flatnonzero(inputs['source_kind']=='historical');jan=np.flatnonzero(inputs['source_kind']=='January')
    assert len(hist)==design['selection']['planned_historical_rows'] and len(jan)==design['selection']['planned_January_rows']
    return manifest,inputs,normalized,hist,jan


def prepare_seed(plan,seed,folder,manifest,inputs,normalized,hist,jan):
    entry=plan['per_seed'][str(seed)];get=lambda key:ROOT/entry[key]
    total=base.READ(ROOT/plan['paths']['X_summary']);saved=base.READ(get('X_summary'));xr=base.READ(get('X_feature_receipt'))
    register=base.READ(get('X_register'))
    assert total['plan_sha256']==base.SHA(ROOT/plan['paths']['X_plan']) and total['fitter_sha256']==base.SHA(XPATH)
    assert saved==total['seeds'][str(seed)] and saved['status']=='terminal_iterate_recorded'
    assert base.SHA(get('X_register'))==saved['fit_register_sha256'] and register['identity']==saved['identity']
    assert xr==saved['feature_receipt']==register['feature_receipt'] and xr['extractor_state_unchanged']
    assert base.SHA(get('X_feature_receipt'))==saved['identity']['feature_receipt_sha256']
    assert base.SHA(get('X_features'))==xr['feature_file_sha256'] and base.SHA(get('X_manifest'))==xr['input_manifest_sha256']
    old=arrays(get('X_features'));oldrows=base.READ(get('X_manifest'))['rows'];positions=np.flatnonzero(old['group']==2)
    assert len(positions)==10000 and np.array_equal(positions,np.arange(positions[0],positions[-1]+1))
    for field,dtype,key in [('features','<f4','feature_array_sha256'),('y','<i8','labels_sha256'),('multiplicity','<f8','multiplicity_float64_sha256'),('group','<i8','group_sha256')]:assert base.ARRAY_SHA(old[field],dtype)==xr[key]
    assert all(row['split']=='train' for row in oldrows)
    source_rows=[oldrows[i] for i in positions];assert np.array_equal([r['input_index'] for r in source_rows],np.arange(10000))
    features=np.empty((10000,448),np.float32);weights=np.empty(10000,np.float64);per_APP={}
    for code,prior in xr['per_APP'].items():
        oldmask=np.asarray([r['APP']==int(code) for r in source_rows]);newmask=inputs['app']==int(code)
        assert int(oldmask.sum())==int(newmask.sum())==prior['full_indices']
        oldweights=old['multiplicity'][positions][oldmask]
        assert np.all(oldweights==oldweights[0]) and oldweights[0]==prior['X_per_index_weight']
        weights[newmask]=oldweights[0]
        before=float(oldweights.sum());after=float(weights[newmask].sum())
        assert abs(before-after)<=RULE['APP_mass_atol'] and abs(after-prior['U_weight'])<=RULE['APP_mass_atol']
        per_APP[code]=dict(APP_name=prior['APP_name'],rows=int(newmask.sum()),January_rows=int((newmask&(inputs['source_kind']=='January')).sum()),
            historical_rows=int((newmask&(inputs['source_kind']=='historical')).sum()),U_weight=prior['U_weight'],X_weight=before,Y_weight=after,
            per_index_weight=float(oldweights[0]),absolute_mass_error=abs(before-after),row_count_preserved=True)
    assert abs(weights.sum()-4800)<=1e-9
    # January join includes the admitted raw500/normalized hashes from the immutable source row.
    with np.load(ROOT/plan['paths']['January_source'],allow_pickle=False) as source:
        eligible=np.flatnonzero(source['y']<0);source_ids=source['id'][eligible];source_apps=source['app'][eligible]
        # Raw reconstruction is only a join check for reused January rows, not a changed model input.
        retained_indices=np.asarray([manifest['rows'][i]['january_source_index'] for i in jan],np.int64)
        january_raw500=base.r.cropped(source['X'][eligible[retained_indices]],500)
    assert np.array_equal(january_raw500,inputs['X'][jan])
    for i,index in zip(jan,retained_indices):
        row=manifest['rows'][i];prior=source_rows[index]
        assert row['source_path']==plan['paths']['January_source']==prior['source_path']
        assert row['source_file_row']==int(eligible[index])==prior['source_file_row']
        assert row['source_id']==int(source_ids[index])==prior['source_id'] and row['app']==int(source_apps[index])==prior['APP']
        features[i]=old['features'][positions[index]]
    initial=torch.load(ROOT/entry['initial_model']['checkpoint_path'],map_location='cpu',weights_only=True)
    initial_sha=base.state_digest(initial);assert initial_sha==xr['extractor_state_sha256']
    assert entry['initial_model']['checkpoint_sha256']==xr['A_checkpoint_sha256']
    model=base.teacher.make_model(entry['config']);model.load_state_dict(initial,strict=True);model.eval().requires_grad_(False)
    captured=[];hook=model.backbone.classifier.register_forward_pre_hook(lambda module,args:captured.append(args[0].detach().clone()))
    error=0.;batches=0
    try:
        with torch.inference_mode():
            for offset in range(0,len(hist),64):
                idx=hist[offset:offset+64];captured.clear();logits=model(torch.from_numpy(normalized[idx]))
                assert len(captured)==1 and captured[0].shape==(len(idx),448)
                expected=F.linear(captured[0],initial['backbone.classifier.weight'],initial['backbone.classifier.bias'])
                error=max(error,float((expected-logits).abs().max()));assert error<=1e-6 and torch.isfinite(captured[0]).all()
                features[idx]=captured[0].numpy();batches+=1
    finally:hook.remove()
    assert base.state_digest(model.state_dict())==initial_sha and np.isfinite(features).all()
    a_head={name:initial['backbone.classifier.'+name].double().clone() for name in ['weight','bias']};del model,initial
    start,end=int(positions[0]),int(positions[-1])+1
    added=[dict(copy.deepcopy(row),group=2,group_name='source_OE',input_index=i,multiplicity=float(weights[i]),known=False) for i,row in enumerate(manifest['rows'])]
    rows=copy.deepcopy(oldrows[:start])+added+copy.deepcopy(oldrows[end:])
    data={key:np.concatenate([old[key][:start],value,old[key][end:]]) for key,value in dict(features=features,y=np.full(10000,-1,np.int64),
        group=np.full(10000,2,np.int64),multiplicity=weights).items()}
    proofs={}
    for role in [0,1,3]:
        before=old['group']==role;after=data['group']==role
        assert all(np.array_equal(old[key][before],data[key][after]) for key in data)
        assert [r for r in oldrows if r['group']==role]==[r for r in rows if r['group']==role]
        proofs[str(role)]=dict(rows=int(after.sum()),weight=float(data['multiplicity'][after].sum()),features_labels_weights_metadata_and_order_exact=True,
            feature_sha256=base.ARRAY_SHA(data['features'][after],'<f4'),multiplicity_sha256=base.ARRAY_SHA(data['multiplicity'][after],'<f8'))
    assert data['features'].shape==(110070,448)
    np.savez_compressed(folder/'features.npz',**data)
    base.write(folder/'input_manifest.json',dict(rows=rows,weight_rule=RULE,APP_count_and_mass_conservation=per_APP,unchanged_X_roles=[0,1,3]))
    shutil.copyfile(get('X_targets'),folder/'source_targets.npz');targets=arrays(folder/'source_targets.npz')
    assert base.SHA(folder/'source_targets.npz')==xr['source_targets_sha256'] and xr['source_target_file_bytes_exact_U']
    assert targets['target_logp'].shape==targets['A_logits'].shape==(100000,20) and targets['target_logp'].dtype==np.float64
    receipt=dict(status='historical_APP_matched_features_prepared',seed=seed,source_OE_rows=10000,January_rows=len(jan),historical_rows=len(hist),
        APP_count=len(per_APP),per_APP=per_APP,APP_count_and_weight_conserved=True,maximum_APP_weight_error=max(v['absolute_mass_error'] for v in per_APP.values()),
        unchanged_X_roles=proofs,unchanged_U_roles=proofs,January_features_reused_exact=True,January_raw500_source_join_exact=True,
        historical_raw500_not_recropped=True,clip_applied_once_to_admitted_raw500=True,source_index_ID_file_row_APP_exact=True,all_rows_TRAIN=True,
        admission_sha256=base.SHA(ROOT/plan['paths']['admission']),admitted_inputs_sha256=base.SHA(ROOT/plan['paths']['train_inputs']),
        X_feature_file_sha256=base.SHA(get('X_features')),feature_file_sha256=base.SHA(folder/'features.npz'),input_manifest_sha256=base.SHA(folder/'input_manifest.json'),
        extractor_state_sha256=initial_sha,A_checkpoint_sha256=entry['initial_model']['checkpoint_sha256'],extractor_state_unchanged=True,
        classifier_input_reconstruction_max_abs_error=error,new_feature_forward_rows=len(hist),new_feature_forward_batches=batches,
        reused_January_feature_rows=len(jan),reused_other_feature_rows=100070,source_target_file_bytes_exact_U=True,new_target_forwards=0,
        source_targets_sha256=base.SHA(folder/'source_targets.npz'),development_forward_rows=0,calibration_fits=0,shape=list(data['features'].shape))
    for field,dtype,key in [('features','<f4','feature_array_sha256'),('y','<i8','labels_sha256'),('multiplicity','<f8','multiplicity_float64_sha256'),('group','<i8','group_sha256')]:receipt[key]=base.ARRAY_SHA(data[field],dtype)
    base.write(folder/'feature_receipt.json',receipt)
    result=base.READ(get('X_result'));assert base.SHA(get('X_result'))==saved['result_sha256'] and base.SHA(get('X_head'))==result['terminal_head_sha256']
    x_head=torch.load(get('X_head'),map_location='cpu',weights_only=True)
    data={key:torch.from_numpy(value).double() if key in ['features','multiplicity'] else torch.from_numpy(value) for key,value in data.items()}
    data.update(rows=rows,a_head=a_head,receipt=receipt)
    return data,torch.from_numpy(targets['target_logp'].copy()),x_head


def prepare_plan():
    xp=base.READ(XHOME/'training_plan.json')
    paths=dict(design=REL(HERE/'design.json'),fitter=REL(__file__),preparer=REL(HERE/'prepare_training_inputs.py'),
        train_manifest=REL(HERE/'admitted_data/input_manifest.json'),train_inputs=REL(HERE/'admitted_data/inputs.npz'),admission=REL(HERE/'admission.json'),admission_plan=REL(HERE/'admission_plan.json'),
        X_plan=REL(XHOME/'training_plan.json'),X_summary=REL(XHOME/'runs/summary.json'),X_fitter=REL(XPATH),S_solver=REL(Path(S.__file__)),
        protocol=xp['paths']['protocol'],January_source=xp['paths']['source_corpus'],source_manifest=xp['paths']['source_manifest'])
    final=(ROOT/paths['design']).is_file();design_path=ROOT/paths['design'] if final else HERE/'design.draft.json';design=base.READ(design_path)
    files=set(paths.values())|{REL(design_path),design['candidate_pool']};per_seed={}
    for seed in [42,43,44]:
        e=dict(initial_model=xp['per_seed'][str(seed)]['initial_model'],config=xp['per_seed'][str(seed)]['config'])
        for key,name in [('X_features','features.npz'),('X_manifest','input_manifest.json'),('X_feature_receipt','feature_receipt.json'),
            ('X_summary','summary.json'),('X_register','fit_register.json'),('X_targets','source_targets.npz'),('X_result','result.json'),('X_head','terminal_head.pt')]:
            e[key]=REL(XHOME/f'runs/seed{seed}/{name}');files.add(e[key])
        files.add(e['initial_model']['checkpoint_path']);per_seed[str(seed)]=e
    if (ROOT/paths['train_manifest']).is_file():
        admitted=base.READ(ROOT/paths['train_manifest']);files.update(admitted['sources_sha256']);files.add(admitted['design_basis_path'])
    for module in list(sys.modules.values())+[X,S,S.L]:
        filename=getattr(module,'__file__',None)
        if filename:
            path=Path(filename).resolve()
            if path.is_file() and path.suffix=='.py' and path.is_relative_to(ROOT) and '.venv' not in path.parts:files.add(REL(path))
    pending=sorted(p for p in files if not (ROOT/p).is_file());sources={p:base.SHA(ROOT/p) for p in sorted(files) if (ROOT/p).is_file()}
    for path,digest in design['sources_sha256'].items():assert base.SHA(ROOT/path)==digest;sources[path]=digest
    assert base.SHA(ROOT/design['candidate_pool'])==design['candidate_pool_sha256']
    hist=design['selection']['planned_historical_rows'];jan=design['selection']['planned_January_rows'];assert hist+jan==10000
    plan=dict(status='draft_pending_design_or_admission' if pending else 'draft_ready_for_training_registration',created_utc=base.NOW(),
        seeds=[42,43,44],arm='Y',output_dir='runs',paths=paths,per_seed=per_seed,sources_sha256=sources,pending_paths=pending,
        optimizer=xp['optimizer'],role_weights=xp['role_weights'],consistency=xp['consistency'],weight_rule=RULE,
        runtime=dict(xp['runtime'],feature_batch=64),
        objective_source_sha256=hashlib.sha256(inspect.getsource(objective).encode()).hexdigest(),
        lbfgs_step_source_sha256=hashlib.sha256(inspect.getsource(torch.optim.LBFGS.step).encode()).hexdigest(),
        expected_new_head_fits=3,expected_new_feature_forward_rows=3*hist,expected_new_feature_forward_batches=3*((hist+63)//64),
        expected_reused_January_feature_rows=3*jan,expected_new_target_forwards=0,expected_new_captures=0,expected_calibration_fits=0,
        matched_reference='X fixed APP rowcounts/per-index weights; exact U source-known/native/targets through X',
        registration_instructions='Root reviews final design and frozen admission, regenerate this draft, then register training_plan.json before any model load, feature extraction or fit')
    if not pending:
        original.verify_sources(plan);admission_data(plan)
        manifest=base.READ(ROOT/paths['train_manifest'])
        for p,h in manifest['sources_sha256'].items():assert sources[p]==h
    base.write(HERE/'training_plan.draft.json',plan)
    print(json.dumps(dict(status=plan['status'],pending_paths=pending,sources=len(sources),new_feature_rows=plan['expected_new_feature_forward_rows'],new_feature_batches=plan['expected_new_feature_forward_batches'])),flush=True)


def execute(plan_path):
    plan=base.READ(plan_path);assert plan['status']=='registered_before_training' and not plan['pending_paths'] and plan['seeds']==[42,43,44]
    assert ROOT/plan['paths']['fitter']==Path(__file__).resolve() and plan['output_dir']=='runs'
    original.verify_sources(plan);design=base.READ(ROOT/plan['paths']['design']);xp=base.READ(ROOT/plan['paths']['X_plan'])
    assert design['status'].startswith('registered_')
    assert plan['optimizer']==xp['optimizer'] and plan['role_weights']==xp['role_weights']==S.ROLE_WEIGHTS
    assert plan['consistency']==xp['consistency']==S.CONSISTENCY and plan['weight_rule']==RULE
    assert plan['objective_source_sha256']==hashlib.sha256(inspect.getsource(objective).encode()).hexdigest()
    assert plan['lbfgs_step_source_sha256']==hashlib.sha256(inspect.getsource(torch.optim.LBFGS.step).encode()).hexdigest()
    manifest,inputs,normalized,hist,jan=admission_data(plan)
    for p,h in manifest['sources_sha256'].items():assert plan['sources_sha256'][p]==h
    protocol=base.READ(ROOT/plan['paths']['protocol']);base.r.runner.legacy.CLASSES=protocol['class_order'];base.teacher.legacy.CLASSES=protocol['class_order']
    assert not set(inputs['app'].tolist()) & set(base.READ(ROOT/plan['paths']['source_manifest'])['codes'])
    output=HERE/'runs';output.mkdir(exist_ok=False);summaries={}
    for seed in plan['seeds']:
        folder=output/f'seed{seed}';folder.mkdir();entry=plan['per_seed'][str(seed)]
        # The global registered plan pins all admission and source bytes before extraction.
        data,targets,x_head=prepare_seed(plan,seed,folder,manifest,inputs,normalized,hist,jan)
        identity=dict(plan_sha256=base.SHA(plan_path),fitter_sha256=base.SHA(__file__),design_sha256=base.SHA(ROOT/plan['paths']['design']),
            X_plan_sha256=base.SHA(ROOT/plan['paths']['X_plan']),X_summary_sha256=base.SHA(ROOT/plan['paths']['X_summary']),
            X_terminal_head_sha256=base.SHA(ROOT/entry['X_head']),A_checkpoint_sha256=entry['initial_model']['checkpoint_sha256'],
            feature_file_sha256=base.SHA(folder/'features.npz'),feature_receipt_sha256=base.SHA(folder/'feature_receipt.json'),
            input_manifest_sha256=base.SHA(folder/'input_manifest.json'),source_targets_sha256=base.SHA(folder/'source_targets.npz'),
            admission_sha256=base.SHA(ROOT/plan['paths']['admission']),admitted_inputs_sha256=base.SHA(ROOT/plan['paths']['train_inputs']))
        base.write(folder/'fit_register.json',dict(status='registered_before_optimizer_execution',registered_utc=base.NOW(),identity=identity,
            settings=plan['optimizer'],role_weights=S.ROLE_WEIGHTS,consistency=S.CONSISTENCY,weight_rule=RULE,feature_receipt=data['receipt'],targets_detached=True))
        result=S.solve(folder,data,plan['optimizer'],seed,targets,x_head);rename={'A':'A','L':'X','S':'Y'}
        for field in ['comparisons','parameter_changes_from_A']:result[field]={rename[k]:v for k,v in result[field].items()}
        result.update(subtype='matched_historical_source_OE_frozen_head',interpretation='Historical within-APP input substitution with X count and mass fixed; not a pure time effect; cap is not convergence',
            X_terminal_head_sha256=identity['X_terminal_head_sha256'],APP_count_and_weight_conserved=True)
        base.write(folder/'result.json',result)
        summary=dict(status=result['status'],seed=seed,identity=identity,feature_receipt=data['receipt'],stop=result['stop'],
            result_path=REL(folder/'result.json'),result_sha256=base.SHA(folder/'result.json'),fit_register_sha256=base.SHA(folder/'fit_register.json'),
            new_head_fits=1,new_parameter_fits=1,new_neural_fits=1,new_feature_forward_rows=len(hist),new_feature_forward_batches=(len(hist)+63)//64,
            new_target_forwards=0,development_forward_rows=0,calibration_fits=0)
        base.write(folder/'summary.json',summary);summaries[str(seed)]=summary
        base.write(output/'progress.json',dict(completed_seeds=list(summaries),updated_utc=base.NOW()))
        del data,targets,x_head;gc.collect()
    original.verify_sources(plan)
    base.write(output/'summary.json',dict(status='training_only_solves_terminal',completed_utc=base.NOW(),seeds=summaries,
        plan_sha256=base.SHA(plan_path),fitter_sha256=base.SHA(__file__),subtype='matched_historical_source_OE_frozen_head',
        new_head_fits=3,new_parameter_fits=3,new_neural_fits=3,new_feature_forward_rows=3*len(hist),new_feature_forward_batches=3*((len(hist)+63)//64),
        new_target_forwards=0,new_captures=0,development_forward_rows=0,source_reference_forward_rows=0,calibration_fits=0,gate_readouts=0,
        APP_count_and_weight_preserved=True,unchanged_X_roles=[0,1,3],policy_adopted=False,final_test_opened=False,sources_unchanged=True))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);actions=parser.add_mutually_exclusive_group(required=True)
    actions.add_argument('--prepare-plan',action='store_true');actions.add_argument('--execute',action='store_true');parser.add_argument('--plan',type=Path,default=HERE/'training_plan.json');args=parser.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    with torch.backends.nnpack.flags(enabled=False):
        if args.prepare_plan:prepare_plan()
        else:execute(args.plan.resolve())
