"""AF old-support weights matched to AE's actual TRAIN service/mode mass."""
from pathlib import Path
import importlib.util
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
AE_PATH=HERE.parent/'2026-10-04_domain_coverage/prepare_training.py'
spec=importlib.util.spec_from_file_location('AF_immutable_AE_preparation',AE_PATH)
AE=importlib.util.module_from_spec(spec);spec.loader.exec_module(AE)
AD=AE.AD
READ,SHA,WRITE,REL,ASHA=AD.READ,AD.sha,AD.write,AD.REL,AD.array_sha


def cell(row):
    return f"{row['group']}/{row['service']}/{row['mode']}"


def reweight(old_m,old_group,old_rows,new_rows):
    """Same source mass; exact AE cell mass redistributed over old rows only."""
    new_y=np.asarray([r['y'] for r in new_rows],np.int64)
    ae_m,new_group=AE.combined_weights(old_m,old_group,new_y)
    ae_rows=old_rows+[dict(row,group=int(new_group[i])) for i,row in enumerate(new_rows)]
    before,targets,positions={},{},{}
    for i,row in enumerate(ae_rows):
        if row['group'] not in [1,3]:continue
        key=cell(row);targets[key]=targets.get(key,0.)+float(ae_m[i])
        if i<len(old_rows):
            positions.setdefault(key,[]).append(i)
            before[key]=before.get(key,0.)+float(old_m[i])
    assert set(targets)==set(positions), 'Every new service/mode requires old TRAIN support'
    result=np.asarray(old_m,np.float64).copy();cells={}
    for key,ii in sorted(positions.items()):
        ii=np.asarray(ii,np.int64)
        result[ii]=np.asarray(old_m)[ii]*(targets[key]/before[key])
        actual=float(result[ii].sum());assert abs(actual-targets[key])<1e-9
        cells[key]=dict(old_rows=len(ii),new_AE_rows=sum(cell(r)==key for r in ae_rows[len(old_rows):]),
            original_U_mass=before[key],AE_target_mass=targets[key],AF_mass=actual,
            AE_q=.25*targets[key]/1600,AF_q=.25*actual/1600,
            old_relative_weight_multiplier=targets[key]/before[key])
    source=np.isin(old_group,[0,2])
    assert np.array_equal(result[source],np.asarray(old_m)[source])
    assert all(abs(float(result[old_group==role].sum())-1600)<1e-9 for role in [1,3])
    return result,dict(cells=cells,all_new_cells_have_old_support=True,source_multiplicities_exact=True,
        old_native_rows=int(np.isin(old_group,[1,3]).sum()),
        old_native_sessions=len({r['capture_id'] for r in old_rows if r['group'] in [1,3]}),
        new_AE_rows_used_as_gate_inputs=0,maximum_cell_q_error=max(abs(v['AE_q']-v['AF_q']) for v in cells.values()))


def weight_inputs(plan,seed):
    entry=plan['per_seed'][str(seed)];paths=entry['old_cache_paths']
    old_rows=READ(ROOT/paths['manifest'])['rows']
    old_receipt=READ(ROOT/paths['feature_receipt'])
    with np.load(ROOT/paths['features'],allow_pickle=False) as file:
        # Preparation inspects only row metadata/weights; no feature scoring.
        m,g,y=[file[key] for key in ['multiplicity','group','y']]
    for value,dtype,key in [(m,'<f8','multiplicity_float64_sha256'),(g,'<i8','group_sha256'),(y,'<i8','labels_sha256')]:
        assert ASHA(value,dtype)==old_receipt[key]
    assert len(old_rows)==len(m) and all(r['group']==int(g[i]) and r['y']==int(y[i])
        and r['multiplicity']==float(m[i]) and r['split']=='train' for i,r in enumerate(old_rows))
    new_rows=READ(ROOT/entry['AE_new_manifest'])['rows']
    ae_receipt=READ(ROOT/entry['AE_feature_receipt'])
    assert ae_receipt['status']=='AE_TRAIN_features_frozen' and ae_receipt['seed']==seed
    assert ae_receipt['input_manifest_sha256']==SHA(ROOT/entry['AE_new_manifest'])
    assert ae_receipt['old_U_cache_paths']==paths
    assert all(ae_receipt['old_U_cache_sha256'][k]==SHA(ROOT/p) for k,p in paths.items())
    assert len(new_rows)==23 and all(r['split']=='train' for r in new_rows)
    ae_m,new_g=AE.combined_weights(m,g,np.asarray([r['y'] for r in new_rows],np.int64))
    assert ASHA(ae_m,'<f8')==ae_receipt['combined_array_sha256']['multiplicity']
    assert ASHA(np.r_[g,new_g],'<i8')==ae_receipt['combined_array_sha256']['group']
    changed,proof=reweight(m,g,old_rows,new_rows)
    return changed,proof


def prepare_seed(plan,plan_sha,seed):
    entry=plan['per_seed'][str(seed)];m,proof=weight_inputs(plan,seed)
    assert proof==entry['cell_mass_control'] and ASHA(m,'<f8')==entry['AF_multiplicity_sha256']
    folder=HERE/plan['output_dir']/'training_weights'/f'seed{seed}'
    folder.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(folder/'multiplicity.npz',multiplicity=m)
    old=READ(ROOT/entry['old_cache_paths']['feature_receipt'])
    receipt=dict(status='AF_old_support_cell_matched_weights_frozen',seed=seed,plan_sha256=plan_sha,
        preparer_sha256=SHA(__file__),source_U_feature_receipt_sha256=SHA(ROOT/entry['old_cache_paths']['feature_receipt']),
        feature_file_sha256=SHA(ROOT/entry['old_cache_paths']['features']),
        input_manifest_sha256=SHA(ROOT/entry['old_cache_paths']['manifest']),
        original_U_features_labels_groups_order_exact=True,original_manifest_weights_are_provenance_not_AF_weights=True,
        shape=entry['old_shape'],extractor_state_sha256=old['extractor_state_sha256'],
        A_checkpoint_sha256=old['A_checkpoint_sha256'],extractor_state_unchanged=True,
        multiplicity_path=REL(folder/'multiplicity.npz'),multiplicity_file_sha256=SHA(folder/'multiplicity.npz'),
        multiplicity_float64_sha256=ASHA(m,'<f8'),cell_mass_control=proof,
        new_encoder_forwards=0,new_feature_rows=0,development_forward_rows=0,calibration_fits=0,frozen_utc=AD.UTC())
    WRITE(folder/'feature_receipt.json',receipt)
    return receipt


def loadtrain(plan,seed):
    entry=plan['per_seed'][str(seed)]
    old,rows=AE.old_arrays(plan,seed)
    receipt=READ(ROOT/entry['cache_paths']['feature_receipt'])
    assert receipt['status']=='AF_old_support_cell_matched_weights_frozen'
    assert SHA(ROOT/receipt['multiplicity_path'])==receipt['multiplicity_file_sha256']
    with np.load(ROOT/receipt['multiplicity_path'],allow_pickle=False) as file:m=file['multiplicity']
    assert ASHA(m,'<f8')==receipt['multiplicity_float64_sha256']==entry['AF_multiplicity_sha256']
    rows=[dict(r,multiplicity=float(m[i]),U_original_multiplicity=r['multiplicity']) for i,r in enumerate(rows)]
    x,d,q,mu,std,zero=AD.weights_and_standardize(old['features'],m,old['group'])
    for key,item in receipt['cell_mass_control']['cells'].items():
        ii=[i for i,r in enumerate(rows) if r['group'] in [1,3] and cell(r)==key]
        assert abs(float(q[ii].sum())-item['AE_q'])<1e-12
    return dict(x=x,domain=d,q=q,mu=mu,std=std,zero_std=zero,group=old['group'],
        multiplicity=m,rows=rows,receipt=receipt)
