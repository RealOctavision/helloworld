"""X: full January TRAIN OE support with each APP's immutable U mass preserved."""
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
S_PATH=HERE.parent/'2026-10-04_native_known_coverage/train_coverage_head.py'
spec=importlib.util.spec_from_file_location('X_immutable_S_solver',S_PATH)
S=importlib.util.module_from_spec(spec);spec.loader.exec_module(S)
base,original,arrays,objective=S.base,S.original,S.arrays,S.objective
UH=HERE.parent/'2026-10-04_matched_instagram_support'
MH=HERE.parent/'2026-10-04_full_source_oe_head'
WH=HERE.parent/'2026-10-04_source_exposure_diagnostic'
CORPUS='experiments/2026-10-01_autoloop/rejector_data/january_rejector_train.npz'
RULE=dict(source_OE_total_weight=4800.,full_source_OE_rows=10000,
    formula='For each January APP c: new per-index weight = sum original U group2 multiplicities for APP c / full January TRAIN outside count for APP c',
    unchanged_U_roles=[0,1,3],all_original_APP_masses_positive=True,APP_mass_atol=1e-9,
    intervention='Expand within-APP support and replace empirical within-APP multiplicities by uniform weights; not a pure sample-count intervention')
REL=lambda p:str(Path(p).resolve().relative_to(ROOT))


def matched_weights(original_apps,original_weights,full_apps):
    codes=np.unique(full_apps);assert np.array_equal(np.unique(original_apps),codes)
    result=np.empty(len(full_apps),np.float64);records={}
    for code in codes:
        old=original_apps==code;new=full_apps==code
        mass=float(original_weights[old].sum());assert mass>0
        result[new]=mass/int(new.sum());after=float(result[new].sum())
        assert abs(after-mass)<=RULE['APP_mass_atol']
        records[str(int(code))]=dict(U_unique_indices=int(old.sum()),full_indices=int(new.sum()),U_weight=mass,X_weight=after,
            X_per_index_weight=float(result[new][0]),absolute_mass_error=abs(after-mass),new_indices=int(new.sum()-old.sum()))
    assert abs(result.sum()-original_weights.sum())<=RULE['APP_mass_atol']
    return result,records


def build_seed(plan,seed):
    """Only existing TRAIN caches and metadata; no model load, logits or optimizer."""
    entry=plan['per_seed'][str(seed)]
    get=lambda key:ROOT/entry[key]
    up=base.READ(ROOT/plan['paths']['U_plan']);us=base.READ(ROOT/plan['paths']['U_summary'])
    saved=base.READ(get('U_summary'));register=base.READ(get('U_register'));ur=base.READ(get('U_feature_receipt'))
    assert us['plan_sha256']==base.SHA(ROOT/plan['paths']['U_plan']) and us['fitter_sha256']==base.SHA(ROOT/plan['paths']['U_fitter'])
    assert saved==us['seeds'][str(seed)] and saved['status']=='terminal_iterate_recorded'
    assert saved['fit_register_sha256']==base.SHA(get('U_register')) and saved['identity']==register['identity']
    assert ur==saved['feature_receipt']==register['feature_receipt'] and ur['extractor_state_unchanged']
    assert base.SHA(get('U_features'))==ur['feature_file_sha256'] and base.SHA(get('U_manifest'))==ur['input_manifest_sha256']
    u=arrays(get('U_features'));urows=base.READ(get('U_manifest'))['rows']
    for field,dtype,key in [('features','<f4','feature_array_sha256'),('y','<i8','labels_sha256'),('group','<i8','group_sha256'),('multiplicity','<f8','multiplicity_float64_sha256')]:assert base.ARRAY_SHA(u[field],dtype)==ur[key]
    assert u['features'].shape==(len(urows),448) and u['features'].dtype==np.float32
    assert all(row['split']=='train' and row['group']==int(u['group'][i]) and row['y']==int(u['y'][i]) and row['multiplicity']==u['multiplicity'][i] for i,row in enumerate(urows))
    assert np.allclose([u['multiplicity'][u['group']==role].sum() for role in range(4)],[100000,1600,4800,1600],rtol=0,atol=1e-9)
    positions=np.flatnonzero(u['group']==2);start,end=int(positions[0]),int(positions[-1])+1
    assert np.array_equal(positions,np.arange(start,end))
    ui=np.asarray([urows[i]['input_index'] for i in positions],np.int64)
    assert len(ui)==len(np.unique(ui))
    # W already verified raw500/crop/clip. Recheck canonical metadata without transforming inputs.
    with np.load(ROOT/CORPUS,allow_pickle=False) as corpus:
        eligible=np.flatnonzero(corpus['y']<0);ids=corpus['id'][eligible];apps=corpus['app'][eligible];dates=corpus['date'][eligible]
    assert len(ids)==10000 and len(np.unique(ids))==10000 and np.char.startswith(dates,'202501').all()
    mr=base.READ(get('M_feature_receipt'));m=arrays(get('M_features'));mrows=base.READ(get('M_manifest'))['rows'];mp=np.flatnonzero(m['group']==2)
    assert base.SHA(get('M_features'))==mr['feature_file_sha256'] and base.SHA(get('M_manifest'))==mr['input_manifest_sha256']
    assert len(mp)==10000 and (m['y'][mp]==-1).all() and m['features'].dtype==np.float32
    mrows=[mrows[i] for i in mp];mf=m['features'][mp].copy();del m
    assert np.array_equal([row['input_index'] for row in mrows],np.arange(10000))
    assert mr['extractor_state_sha256']==ur['extractor_state_sha256'] and mr['A_checkpoint_sha256']==ur['A_checkpoint_sha256']==entry['initial_model']['checkpoint_sha256']
    assert mr['extractor_state_unchanged'] and mr['input_receipt']['cached_OE_index_file_row_id_normalized_input_join_exact']
    w=base.READ(ROOT/plan['paths']['W_identity'])['seeds'][str(seed)]
    assert w['M_V_U_overlap_feature_exact'] and w['source_index_ID_file_row_exact'] and w['extractor_state_sha256']==ur['extractor_state_sha256']
    assert w['source_normalized_sha256']==mr['input_receipt']['normalized_full_source_OE_input_sha256']
    assert base.ARRAY_SHA(ids,'<u4')==mr['input_receipt']['source_OE_ids_sha256']
    assert base.ARRAY_SHA(eligible,'<i8')==mr['input_receipt']['eligible_file_rows_sha256']
    for index,row in enumerate(mrows):
        assert row['source_path']==CORPUS and row['source_id']==int(ids[index]) and row['source_file_row']==int(eligible[index]) and row['split']=='train' and row['y']==-1
    for i,index in zip(positions,ui):
        row=urows[i]
        assert row['source_path']==CORPUS and row['source_id']==int(ids[index]) and row['source_file_row']==int(eligible[index])
    assert np.array_equal(u['features'][positions],mf[ui])
    weights,by_app=matched_weights(apps[ui],u['multiplicity'][positions],apps)
    names=base.READ(ROOT/plan['paths']['source_manifest'])['app_names']
    for code,record in by_app.items():record['APP_name']=names[code]
    newrows=[]
    for i,row in enumerate(mrows):
        newrows.append(dict(copy.deepcopy(row),multiplicity=float(weights[i]),APP=int(apps[i]),APP_name=names[str(int(apps[i]))],
            X_weight_rule='Uniform within APP, original U total APP weight preserved'))
    rows=copy.deepcopy(urows[:start])+newrows+copy.deepcopy(urows[end:])
    data={key:np.concatenate([u[key][:start],value,u[key][end:]]) for key,value in dict(features=mf,y=np.full(10000,-1,np.int64),
        group=np.full(10000,2,np.int64),multiplicity=weights).items()}
    proofs={}
    for role in [0,1,3]:
        umask=u['group']==role;xmask=data['group']==role
        for field in data:assert np.array_equal(data[field][xmask],u[field][umask])
        oldrows=[row for row in urows if row['group']==role];nowrows=[row for row in rows if row['group']==role]
        assert oldrows==nowrows
        proofs[str(role)]=dict(rows=int(umask.sum()),weight=float(u['multiplicity'][umask].sum()),features_labels_weights_metadata_and_order_exact=True,
            feature_sha256=base.ARRAY_SHA(data['features'][xmask],'<f4'),multiplicity_sha256=base.ARRAY_SHA(data['multiplicity'][xmask],'<f8'))
    assert np.allclose([data['multiplicity'][data['group']==role].sum() for role in range(4)],[100000,1600,4800,1600],rtol=0,atol=1e-9)
    result=base.READ(get('U_result'));assert base.SHA(get('U_result'))==saved['result_sha256']
    assert base.SHA(get('U_head'))==result['terminal_head_sha256']
    assert base.SHA(get('U_targets'))==saved['identity']['source_targets_sha256']==ur['source_targets_sha256']
    assert entry['initial_model']==up['per_seed'][str(seed)]['initial_model']
    receipt=dict(seed=seed,source_OE_rows=10000,U_source_OE_rows=len(ui),newly_supported_source_OE_indices=10000-len(ui),
        APP_count=len(by_app),all_APPs_have_positive_U_support=True,per_APP=by_app,
        APP_total_weight_conserved=True,maximum_APP_weight_error=max(v['absolute_mass_error'] for v in by_app.values()),
        source_OE_weight_before=float(u['multiplicity'][positions].sum()),source_OE_weight_after=float(weights.sum()),
        unchanged_U_roles=proofs,M_U_overlap_features_exact=True,source_index_ID_file_row_APP_exact=True,all_rows_TRAIN=True,
        M_feature_file_sha256=base.SHA(get('M_features')),U_feature_file_sha256=base.SHA(get('U_features')),
        extractor_state_sha256=ur['extractor_state_sha256'],A_checkpoint_sha256=ur['A_checkpoint_sha256'],extractor_state_unchanged=True,
        source_target_file_bytes_exact_U=True,source_targets_sha256=base.SHA(get('U_targets')),
        new_feature_forward_rows=0,new_feature_forward_batches=0,new_target_forwards=0,development_forward_rows=0,calibration_fits=0,
        original_U_source_indices_sha256=base.ARRAY_SHA(ui,'<i8'),canonical_source_ids_sha256=base.ARRAY_SHA(ids,'<u4'),
        source_APP_sha256=base.ARRAY_SHA(apps,'<i2'),group2_feature_sha256=base.ARRAY_SHA(mf,'<f4'),group2_weight_sha256=base.ARRAY_SHA(weights,'<f8'),shape=list(data['features'].shape))
    return data,rows,receipt


def prepare_plan():
    paths=dict(design=REL(HERE/'design.json'),fitter=REL(__file__),U_plan=REL(UH/'training_plan.json'),U_summary=REL(UH/'runs/summary.json'),
        U_fitter=REL(UH/'train_matched_head.py'),S_solver=REL(S_PATH),protocol='experiments/2026-10-03_input_contract/frozen_protocol.json',
        source_corpus=CORPUS,source_manifest='experiments/2026-10-01_autoloop/rejector_data/data_manifest.json',
        source_builder='experiments/2026-10-01_autoloop/prepare_rejector_data.py',W_identity=REL(WH/'identity_receipt.json'),W_plan=REL(WH/'plan.json'),
        W_readout=REL(WH/'readout.json'),W_decision=REL(WH/'decision.json'),M_plan=REL(MH/'execution_plan.json'),M_summary=REL(MH/'runs/summary.json'))
    final=(ROOT/paths['design']).exists();design_path=ROOT/paths['design'] if final else HERE/'design.draft.json'
    design=base.READ(design_path);up=base.READ(ROOT/paths['U_plan'])
    assert design['training']['optimizer']==up['optimizer'] and design['training']['role_weights']==up['role_weights']==S.ROLE_WEIGHTS
    assert design['training']['consistency']==up['consistency']==S.CONSISTENCY and design['training']['weight_rule']==RULE
    files=set(paths.values())|{REL(design_path)};entries={}
    for seed in [42,43,44]:
        e=dict(initial_model=up['per_seed'][str(seed)]['initial_model'],config=up['per_seed'][str(seed)]['config'])
        for label,home in [('U',UH),('M',MH)]:
            names=[('features','features.npz'),('manifest','input_manifest.json'),('feature_receipt','feature_receipt.json')]
            if label=='U':names += [('summary','summary.json'),('register','fit_register.json'),('targets','source_targets.npz'),('result','result.json'),('head','terminal_head.pt')]
            for key,name in names:e[label+'_'+key]=REL(home/f'runs/seed{seed}/{name}');files.add(e[label+'_'+key])
        files.add(e['initial_model']['checkpoint_path']);entries[str(seed)]=e
    for module in list(sys.modules.values())+[S,S.L]:
        filename=getattr(module,'__file__',None)
        if filename:
            p=Path(filename).resolve()
            if p.is_file() and p.suffix=='.py' and p.is_relative_to(ROOT) and '.venv' not in p.parts:files.add(REL(p))
    sources={p:base.SHA(ROOT/p) for p in sorted(files) if (ROOT/p).is_file()}
    for p,h in design['sources_sha256'].items():assert base.SHA(ROOT/p)==h;sources[p]=h
    plan=dict(status='draft_pending_registered_design' if not final else 'draft_ready_for_training_registration',created_utc=base.NOW(),
        seeds=[42,43,44],arm='X',output_dir='runs',paths=paths,per_seed=entries,optimizer=up['optimizer'],role_weights=S.ROLE_WEIGHTS,
        consistency=S.CONSISTENCY,weight_rule=RULE,runtime=up['runtime'],sources_sha256=sources,
        pending_paths=[] if final else [paths['design']],
        lbfgs_step_source_sha256=hashlib.sha256(inspect.getsource(torch.optim.LBFGS.step).encode()).hexdigest(),
        objective_source_sha256=hashlib.sha256(inspect.getsource(objective).encode()).hexdigest(),
        expected_new_head_fits=3,expected_new_feature_forward_rows=0,expected_new_feature_forward_batches=0,expected_new_target_forwards=0,
        expected_new_captures=0,expected_development_forward_rows=0,expected_calibration_fits=0,
        registration_instructions='Root reviews and freezes design.json, reruns --prepare-plan, then freezes training_plan.json status registered_before_training with registered_utc. No fitting before registration.')
    original.verify_sources(plan);inventory={}
    for seed in plan['seeds']:
        data,rows,receipt=build_seed(plan,seed);inventory[str(seed)]=receipt;del data,rows;gc.collect()
    inventory_path=HERE/'coverage_inventory.json'
    base.write(inventory_path,dict(status='TRAIN_cache_and_APP_mass_prepared_without_scoring_or_fit',created_utc=base.NOW(),seeds=inventory,
        new_model_loads=0,new_model_forwards=0,new_fits=0,new_calibrations=0,new_target_forwards=0))
    plan['paths']['inventory']=REL(inventory_path);plan['sources_sha256'][REL(inventory_path)]=base.SHA(inventory_path)
    base.write(HERE/'training_plan.draft.json',plan)
    print(json.dumps(dict(status=plan['status'],pending_paths=plan['pending_paths'],inventory_sha256=base.SHA(inventory_path),
        seeds={k:dict(APP_count=v['APP_count'],U_unique=v['U_source_OE_rows'],X_unique=v['source_OE_rows'],max_weight_error=v['maximum_APP_weight_error'],role_counts={r:x['rows'] for r,x in v['unchanged_U_roles'].items()}) for k,v in inventory.items()})),flush=True)


def execute(plan_path):
    plan=base.READ(plan_path);assert plan['status']=='registered_before_training' and not plan['pending_paths'] and plan['seeds']==[42,43,44]
    assert plan['output_dir']=='runs' and ROOT/plan['paths']['fitter']==Path(__file__).resolve()
    original.verify_sources(plan);design=base.READ(ROOT/plan['paths']['design']);up=base.READ(ROOT/plan['paths']['U_plan'])
    assert design['status']=='registered_before_any_X_fit'
    assert plan['optimizer']==design['training']['optimizer']==up['optimizer']
    assert plan['role_weights']==design['training']['role_weights']==S.ROLE_WEIGHTS
    assert plan['consistency']==design['training']['consistency']==S.CONSISTENCY and plan['weight_rule']==design['training']['weight_rule']==RULE
    assert plan['objective_source_sha256']==hashlib.sha256(inspect.getsource(objective).encode()).hexdigest()
    assert plan['lbfgs_step_source_sha256']==hashlib.sha256(inspect.getsource(torch.optim.LBFGS.step).encode()).hexdigest()
    inventory=base.READ(ROOT/plan['paths']['inventory']);output=HERE/'runs';output.mkdir(exist_ok=False);summaries={}
    for seed in plan['seeds']:
        folder=output/f'seed{seed}';folder.mkdir();entry=plan['per_seed'][str(seed)]
        data,rows,receipt=build_seed(plan,seed);assert receipt==inventory['seeds'][str(seed)]
        np.savez_compressed(folder/'features.npz',**data)
        base.write(folder/'input_manifest.json',dict(rows=rows,weight_rule=RULE,APP_weight_conservation=receipt['per_APP'],unchanged_U_roles=[0,1,3]))
        shutil.copyfile(ROOT/entry['U_targets'],folder/'source_targets.npz');targets=arrays(folder/'source_targets.npz')
        assert targets['target_logp'].shape==targets['A_logits'].shape==(100000,20) and targets['target_logp'].dtype==np.float64
        assert base.SHA(folder/'source_targets.npz')==receipt['source_targets_sha256']
        receipt.update(status='matched_APP_source_OE_features_prepared',feature_file_sha256=base.SHA(folder/'features.npz'),input_manifest_sha256=base.SHA(folder/'input_manifest.json'))
        for field,dtype,key in [('features','<f4','feature_array_sha256'),('y','<i8','labels_sha256'),('multiplicity','<f8','multiplicity_float64_sha256'),('group','<i8','group_sha256')]:receipt[key]=base.ARRAY_SHA(data[field],dtype)
        base.write(folder/'feature_receipt.json',receipt)
        initial=torch.load(ROOT/entry['initial_model']['checkpoint_path'],map_location='cpu',weights_only=True)
        assert base.state_digest(initial)==receipt['extractor_state_sha256']
        a_head={name:initial['backbone.classifier.'+name].double().clone() for name in ['weight','bias']};del initial
        u_head=torch.load(ROOT/entry['U_head'],map_location='cpu',weights_only=True)
        data={key:torch.from_numpy(value).double() if key in ['features','multiplicity'] else torch.from_numpy(value) for key,value in data.items()}
        data.update(rows=rows,a_head=a_head,receipt=receipt);target=torch.from_numpy(targets['target_logp'].copy());del targets
        identity=dict(plan_sha256=base.SHA(plan_path),fitter_sha256=base.SHA(__file__),design_sha256=base.SHA(ROOT/plan['paths']['design']),
            U_plan_sha256=base.SHA(ROOT/plan['paths']['U_plan']),U_summary_sha256=base.SHA(ROOT/plan['paths']['U_summary']),
            U_terminal_head_sha256=base.SHA(ROOT/entry['U_head']),A_checkpoint_sha256=entry['initial_model']['checkpoint_sha256'],
            feature_file_sha256=base.SHA(folder/'features.npz'),feature_receipt_sha256=base.SHA(folder/'feature_receipt.json'),
            input_manifest_sha256=base.SHA(folder/'input_manifest.json'),source_targets_sha256=base.SHA(folder/'source_targets.npz'),
            inventory_sha256=base.SHA(ROOT/plan['paths']['inventory']))
        base.write(folder/'fit_register.json',dict(status='registered_before_optimizer_execution',registered_utc=base.NOW(),identity=identity,
            settings=plan['optimizer'],role_weights=S.ROLE_WEIGHTS,consistency=S.CONSISTENCY,weight_rule=RULE,feature_receipt=receipt,targets_detached=True))
        result=S.solve(folder,data,plan['optimizer'],seed,target,u_head)
        rename={'A':'A','L':'U','S':'X'}
        for field in ['comparisons','parameter_changes_from_A']:result[field]={rename[k]:v for k,v in result[field].items()}
        result.update(subtype='matched_APP_source_OE_coverage_frozen_head',interpretation=RULE['intervention']+'; sole terminal iteration cap does not imply convergence',
            U_terminal_head_sha256=identity['U_terminal_head_sha256'],APP_total_weight_conserved=True)
        base.write(folder/'result.json',result)
        summary=dict(status=result['status'],seed=seed,identity=identity,feature_receipt=receipt,stop=result['stop'],result_path=REL(folder/'result.json'),
            result_sha256=base.SHA(folder/'result.json'),fit_register_sha256=base.SHA(folder/'fit_register.json'),
            new_head_fits=1,new_parameter_fits=1,new_neural_fits=1,new_feature_forward_rows=0,new_feature_forward_batches=0,new_target_forwards=0,development_forward_rows=0,calibration_fits=0)
        base.write(folder/'summary.json',summary);summaries[str(seed)]=summary
        base.write(output/'progress.json',dict(completed_seeds=list(summaries),updated_utc=base.NOW()))
        del data,rows,target,u_head,a_head;gc.collect()
    original.verify_sources(plan)
    base.write(output/'summary.json',dict(status='training_only_solves_terminal',completed_utc=base.NOW(),seeds=summaries,
        plan_sha256=base.SHA(plan_path),fitter_sha256=base.SHA(__file__),subtype='matched_APP_source_OE_coverage_frozen_head',
        new_head_fits=3,new_parameter_fits=3,new_neural_fits=3,new_feature_forward_rows=0,new_feature_forward_batches=0,new_target_forwards=0,
        new_captures=0,development_forward_rows=0,source_reference_forward_rows=0,calibration_fits=0,gate_readouts=0,
        APP_total_weights_preserved=True,unchanged_U_roles=[0,1,3],policy_adopted=False,final_test_opened=False,sources_unchanged=True))


def self_check():
    # Identical within-APP feature patterns must preserve objective/gradient after mass redistribution.
    apps=np.array([7,7,9]);weights=np.array([1.,3.,8.]);full=np.array([7,7,7,7,9,9])
    expanded,receipt=matched_weights(apps,weights,full)
    rng=np.random.default_rng(41);x=torch.tensor(rng.normal(size=(6,448)),dtype=torch.float64)
    old=torch.cat([x[:2],x[[2,2,3]],x[4:5]]);new=torch.cat([x[:2],x[[2,2,2,2,3,3]],x[4:5]])
    oy=torch.tensor([1,2,-1,-1,-1,-1]);ny=torch.tensor([1,2]+[-1]*7)
    og=torch.tensor([0,1,2,2,2,3]);ng=torch.tensor([0,1]+[2]*6+[3])
    ow=torch.tensor([10.,10.,1.,3.,8.,10.],dtype=torch.float64);nw=torch.tensor([10.,10.,*expanded.tolist(),10.],dtype=torch.float64)
    w=torch.tensor(rng.normal(size=(20,448))*.01,dtype=torch.float64,requires_grad=True);b=torch.zeros(20,dtype=torch.float64,requires_grad=True)
    target=F.log_softmax(F.linear(x[:1],w,b)/2,dim=1).detach()
    before=objective(old,oy,ow,og,w,b,target)[0];bg=torch.autograd.grad(before,(w,b))
    after=objective(new,ny,nw,ng,w,b,target)[0];ag=torch.autograd.grad(after,(w,b))
    error=abs(float(after.detach()-before.detach()));ge=max(float((a-z).abs().max()) for a,z in zip(ag,bg))
    assert error<1e-12 and ge<1e-12
    result=dict(status='synthetic_APP_mass_equivalence_passed',loss_abs_error=error,gradient_max_abs_error=ge,per_APP=receipt,new_model_loads=0,new_fits=0)
    base.write(HERE/'calculation_check.json',result);print(json.dumps(result))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);action=parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--prepare-plan',action='store_true');action.add_argument('--execute',action='store_true');action.add_argument('--self-check',action='store_true')
    parser.add_argument('--plan',type=Path,default=HERE/'training_plan.json');args=parser.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    with torch.backends.nnpack.flags(enabled=False):
        if args.prepare_plan:prepare_plan()
        elif args.self_check:self_check()
        else:execute(args.plan.resolve())
