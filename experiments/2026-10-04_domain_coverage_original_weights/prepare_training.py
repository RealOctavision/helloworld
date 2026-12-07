"""AG: keep AE support/within-cell weights and restore original AD cell mass."""
from pathlib import Path
import importlib.util
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
AE_PATH=HERE.parent/'2026-10-04_domain_coverage/prepare_training.py'
spec=importlib.util.spec_from_file_location('AG_immutable_AE_preparation',AE_PATH)
AE=importlib.util.module_from_spec(spec);spec.loader.exec_module(AE)
AD=AE.AD
READ,SHA,WRITE,REL,ASHA=AD.READ,AD.sha,AD.write,AD.REL,AD.array_sha


def cell(row):
    return f"{row['group']}/{row['service']}/{row['mode']}"


def expanded_data(plan,seed):
    entry=plan['per_seed'][str(seed)]
    old,old_rows=AE.old_arrays(plan,seed)
    receipt=READ(ROOT/entry['AE_feature_receipt'])
    assert receipt['seed']==seed and receipt['status']=='AE_TRAIN_features_frozen'
    assert receipt['input_manifest_sha256']==SHA(ROOT/entry['AE_new_manifest'])
    assert receipt['feature_file_sha256']==SHA(ROOT/entry['AE_new_features'])
    assert receipt['old_U_cache_paths']==entry['old_cache_paths']
    assert all(receipt['old_U_cache_sha256'][k]==SHA(ROOT/v) for k,v in entry['old_cache_paths'].items())
    assert receipt['extractor_state_sha256']==entry['extractor_state_sha256']
    new_rows=READ(ROOT/entry['AE_new_manifest'])['rows']
    with np.load(ROOT/entry['AE_new_features'],allow_pickle=False) as file:
        features,y=file['features'],file['y']
    assert features.shape==(23,448) and features.dtype==np.float32 and len(new_rows)==23
    assert all(r['split']=='train' and r['y']==int(y[i]) for i,r in enumerate(new_rows))
    expanded,rows=AE.assemble(old,old_rows,features,y,new_rows)
    for key,dtype in [('features','<f4'),('y','<i8'),('group','<i8'),('multiplicity','<f8')]:
        assert ASHA(expanded[key],dtype)==receipt['combined_array_sha256'][key]
    assert np.array_equal(expanded['features'][:len(old_rows)],old['features'])
    return old,old_rows,expanded,rows


def reweight(old_m,old_rows,ae_m,rows):
    original,positions={},{}
    for row,value in zip(old_rows,old_m):
        if row['group'] in [1,3]:original[cell(row)]=original.get(cell(row),0.)+float(value)
    for i,row in enumerate(rows):
        if row['group'] in [1,3]:positions.setdefault(cell(row),[]).append(i)
    assert set(original)==set(positions), 'Expanded cells must all have original TRAIN support'
    result=np.asarray(ae_m,np.float64).copy();cells={}
    for key,ii in sorted(positions.items()):
        ii=np.asarray(ii,np.int64);ae_total=float(np.asarray(ae_m)[ii].sum())
        factor=original[key]/ae_total
        result[ii]=np.asarray(ae_m)[ii]*factor
        actual=float(result[ii].sum());assert abs(actual-original[key])<1e-9
        assert np.array_equal(result[ii],np.asarray(ae_m)[ii]*factor)
        cells[key]=dict(AD_mass=original[key],AE_mass=ae_total,AG_mass=actual,
            AD_q=.25*original[key]/1600,AG_q=.25*actual/1600,
            AE_within_cell_common_multiplier=factor,
            old_rows=sum(cell(r)==key for r in old_rows if r['group'] in [1,3]),expanded_rows=len(ii))
    group=np.asarray([r['group'] for r in rows],np.int64);source=np.isin(group,[0,2])
    assert np.array_equal(result[source],np.asarray(ae_m)[source])
    assert all(abs(float(result[group==r].sum())-1600)<1e-9 for r in [1,3])
    return result,dict(cells=cells,all_new_cells_have_old_support=True,
        source_multiplicities_exact=True,AE_within_cell_relative_weights_preserved=True,
        old_native_rows=sum(r['group'] in [1,3] for r in old_rows),
        old_native_sessions=len({r['capture_id'] for r in old_rows if r['group'] in [1,3]}),
        total_native_rows=int(np.isin(group,[1,3]).sum()),
        total_native_sessions=len({r['capture_id'] for r in rows if r['group'] in [1,3]}),
        maximum_cell_q_error=max(abs(v['AD_q']-v['AG_q']) for v in cells.values()))


def weight_inputs(plan,seed):
    old,old_rows,expanded,rows=expanded_data(plan,seed)
    m,proof=reweight(old['multiplicity'],old_rows,expanded['multiplicity'],rows)
    proof['shape']=list(expanded['features'].shape)
    proof['AE_features_labels_groups_order_exact']=True
    return m,proof


def prepare_seed(plan,plan_sha,seed):
    entry=plan['per_seed'][str(seed)];m,proof=weight_inputs(plan,seed)
    assert proof==entry['cell_mass_control'] and ASHA(m,'<f8')==entry['AG_multiplicity_sha256']
    folder=HERE/plan['output_dir']/'training_weights'/f'seed{seed}';folder.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(folder/'multiplicity.npz',multiplicity=m)
    receipt=dict(status='AG_expanded_support_original_cell_weights_frozen',seed=seed,plan_sha256=plan_sha,
        preparer_sha256=SHA(__file__),AE_feature_receipt_sha256=SHA(ROOT/entry['AE_feature_receipt']),
        old_U_feature_file_sha256=SHA(ROOT/entry['old_cache_paths']['features']),
        AE_new_feature_file_sha256=SHA(ROOT/entry['AE_new_features']),
        old_U_manifest_sha256=SHA(ROOT/entry['old_cache_paths']['manifest']),
        AE_new_manifest_sha256=SHA(ROOT/entry['AE_new_manifest']),
        AE_features_labels_groups_order_exact=True,shape=proof['shape'],
        extractor_state_sha256=entry['extractor_state_sha256'],A_checkpoint_sha256=entry['original_A_checkpoint']['checkpoint_sha256'],
        extractor_state_unchanged=True,multiplicity_path=REL(folder/'multiplicity.npz'),
        multiplicity_file_sha256=SHA(folder/'multiplicity.npz'),multiplicity_float64_sha256=ASHA(m,'<f8'),
        cell_mass_control=proof,new_encoder_forwards=0,new_feature_rows=0,development_forward_rows=0,
        calibration_fits=0,frozen_utc=AD.UTC())
    WRITE(folder/'feature_receipt.json',receipt)
    return receipt


def loadtrain(plan,seed):
    entry=plan['per_seed'][str(seed)];old,old_rows,expanded,rows=expanded_data(plan,seed)
    receipt=READ(ROOT/entry['cache_paths']['feature_receipt'])
    assert receipt['status']=='AG_expanded_support_original_cell_weights_frozen'
    assert SHA(ROOT/receipt['multiplicity_path'])==receipt['multiplicity_file_sha256']
    with np.load(ROOT/receipt['multiplicity_path'],allow_pickle=False) as file:m=file['multiplicity']
    assert ASHA(m,'<f8')==receipt['multiplicity_float64_sha256']==entry['AG_multiplicity_sha256']
    rows=[dict(r,multiplicity=float(m[i]),AE_original_multiplicity=r['multiplicity']) for i,r in enumerate(rows)]
    x,d,q,mu,std,zero=AD.weights_and_standardize(expanded['features'],m,expanded['group'])
    for key,v in receipt['cell_mass_control']['cells'].items():
        ii=[i for i,r in enumerate(rows) if r['group'] in [1,3] and cell(r)==key]
        assert abs(float(q[ii].sum())-v['AD_q'])<1e-12
    return dict(x=x,domain=d,q=q,mu=mu,std=std,zero_std=zero,group=expanded['group'],multiplicity=m,rows=rows,receipt=receipt)
