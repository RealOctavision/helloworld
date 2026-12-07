"""Materialize and freeze the matched Q1 weighting/KD campaign; never trains.

Original pool, selections, teacher checkpoints, and student initial states are
read-only. GPU preflight and actual execution are separate root-supervised steps.
"""
from pathlib import Path
from datetime import datetime, timezone
import importlib.metadata
import json
import math
import shutil
import zipfile
import difflib

import numpy as np
import torch

from models import Teacher, make_student
from train_campaign_e3 import array_digest, digest, dump, exact_keys, load_data, state_digest, validate_protocol

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OLD=HERE.parent/'2026-11-02_q1_teacher_kd'
FROZEN_SOURCES={
    'models.py':'0815313606e8d06d93b053a3358b6001e81046a73e050e9713af15cf33262680',
    'train_campaign.py':'520c4d69e030d53f0fffdf02af6f73fbe98bca0bd6268d6149d2010efb3f6610',
}
DEADLINES=dict(no_new_job_utc='2026-11-04T22:30:00+00:00',
               training_stop_utc='2026-11-04T22:45:00+00:00',
               recovery_deadline_utc='2026-11-04T23:00:00+00:00')


def read(path):
    return json.loads(path.read_text())


def original(path,sources):
    sources[str(path.relative_to(ROOT))]=digest(path)
    return path


def identical_copy(source,destination):
    expected=digest(source);shutil.copyfile(source,destination)
    if digest(destination)!=expected:
        raise AssertionError('Copied file changed: '+str(destination))
    return expected


def main():
    out=HERE/'e3_inputs'
    if any((HERE/name).exists() for name in ['protocol_e3.json','protocol_e3_preflight.json','e3_bundle.zip']):
        raise FileExistsError('Preserve an existing E3 preparation; no implicit replacement')
    # The first schema check stopped before materialization because original Q1
    # uses int32, unlike E2 float32. Resume only that exact single-copy state.
    if out.exists():
        assert sorted(p.name for p in out.iterdir())==['validation_february.npz']
        assert digest(out/'validation_february.npz')==digest(OLD/'inputs/google_only20_validation.npz')
    for name,expected in FROZEN_SOURCES.items():
        if digest(HERE/name)!=expected:
            raise ValueError('Frozen shared source differs: '+name)
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    sources={};out.mkdir(exist_ok=True)
    source_diff=''.join(difflib.unified_diff((HERE/'train_campaign.py').read_text().splitlines(keepends=True),
        (HERE/'train_campaign_e3.py').read_text().splitlines(keepends=True),
        fromfile='frozen_E2/train_campaign.py',tofile='E3/train_campaign_e3.py'))
    (out/'runner_compatibility.diff').write_text(source_diff)
    index_path=original(OLD/'inputs/index.json',sources)
    initial_index_path=original(OLD/'initial_states/index.json',sources)
    index,initial_index=read(index_path),read(initial_index_path)
    spec=index['datasets']['google_q1matched5000'];classes=spec['classes']
    assert len(classes)==20 and spec['cohort']=='google_only20'
    pool_path=original(OLD/spec['pool_path'],sources)
    selection_path=original(OLD/index['selections_path'],sources)
    validation_source=original(OLD/spec['validation_path'],sources)
    with np.load(pool_path,allow_pickle=False) as source:
        pool={k:source[k] for k in ['X','y','id','month'] if k in source}
    with np.load(selection_path,allow_pickle=False) as source:
        selections={k:source[k] for k in spec['selection_keys'].values()}
    validation_path=out/'validation_february.npz'
    validation_sha=identical_copy(validation_source,validation_path)
    validation=load_data(validation_path,20)
    assert len(validation['y'])==3933
    dependencies=dict(cesnet_models=importlib.metadata.version('cesnet-models'),
        cesnet_requires=importlib.metadata.requires('cesnet-models'),
        local_torch=str(torch.__version__),local_numpy=str(np.__version__),
        gpu_install='python -m pip install cesnet-models==0.4.1',
        note='Use the existing CUDA-enabled PyTorch runtime; do not replace torch with a CPU-only build. No public checkpoint download: supplied teacher state is complete.')
    assert dependencies['cesnet_models']=='0.4.1'
    dump(out/'dependencies.json',dependencies)
    records={}
    for seed in [301,302]:
        indices=selections[spec['selection_keys'][str(seed)]]
        assert indices.ndim==1 and len(np.unique(indices))==len(indices)==61941
        data={k:v[indices] for k,v in pool.items()}
        train_path=out/f'train_q1_s{seed}.npz'
        np.savez_compressed(train_path,**data)
        train=load_data(train_path,20)
        assert all(np.array_equal(train[k],data[k]) for k in ['X','y','id','month'])
        assert np.intersect1d(train['id'],validation['id']).size==0
        assert np.intersect1d(exact_keys(train['X']),exact_keys(validation['X'])).size==0
        counts=np.bincount(train['y'],minlength=20)
        assert math.ceil(len(train['y'])/512)==121
        hashes=dict(training_id_sha256=array_digest(train['id']),
                    training_ppi_sha256=array_digest(train['X']),
                    training_y_sha256=array_digest(train['y']))
        teacher_dir=OLD/f'recovered/google_q1matched5000_teacher_e500_s{seed}'
        teacher_source=original(teacher_dir/'best.pt',sources)
        teacher_metrics_path=original(teacher_dir/'metrics.json',sources)
        tm=read(teacher_metrics_path)
        assert digest(teacher_source)==tm['artifact_sha256']['best.pt']
        teacher_path=out/f'teacher_best_s{seed}.pt'
        teacher_sha=identical_copy(teacher_source,teacher_path)
        cp=torch.load(teacher_path,map_location='cpu',weights_only=True)
        assert cp['meta']['variant']=='teacher' and cp['meta']['seed']==seed and cp['meta']['classes']==classes
        for key,value in hashes.items():
            assert cp['meta'][key]==tm[key]==value,(seed,key)
        assert cp['meta']['validation_sha256']==validation_sha
        assert counts.tolist()==cp['meta']['training_class_counts']
        ce=initial_index['google_only20'][str(seed)]['student_ce']
        kd=initial_index['google_only20'][str(seed)]['student_kd']
        assert ce==kd,'Original CE/KD initialization references differ'
        initial_source=original(OLD/ce['file'],sources)
        assert digest(initial_source)==ce['file_sha256']
        initial_path=out/f'student_initial_s{seed}.pt'
        initial_sha=identical_copy(initial_source,initial_path)
        init=torch.load(initial_path,map_location='cpu',weights_only=True)
        student=make_student(20,seed).eval();student.load_state_dict(init['model'],strict=True)
        assert state_digest(student)==ce['state_sha256']
        assert sum(p.numel() for p in student.parameters())==32956
        teacher=Teacher(20).eval().requires_grad_(False);teacher.load_state_dict(cp['model'],strict=True)
        assert sum(p.numel() for p in teacher.parameters())==695593
        tbefore=state_digest(teacher);sbefore=state_digest(student)
        with torch.inference_mode(),torch.backends.nnpack.flags(enabled=False):
            original_x=torch.tensor(train['X'][:4]);x=original_x.float()
            tz,sz=teacher(x),student(x)
            assert torch.equal(tz,teacher(original_x)) and torch.equal(sz,student(original_x))
        assert tz.shape==sz.shape==(4,20) and torch.isfinite(tz).all() and torch.isfinite(sz).all()
        assert tbefore==state_digest(teacher) and sbefore==state_digest(student)
        records[str(seed)]=dict(train_path=str(train_path.relative_to(HERE)),train_file_sha256=digest(train_path),
            source_selection_key=spec['selection_keys'][str(seed)],selection_indices_sha256=array_digest(indices),
            **hashes,rows=len(train['y']),class_counts=counts.tolist(),
            month_counts={str(int(m)):int(n) for m,n in zip(*np.unique(train['month'],return_counts=True))},
            teacher_path=str(teacher_path.relative_to(HERE)),teacher_file_sha256=teacher_sha,
            teacher_selected_epoch=cp['epoch'],teacher_training_identity_exact=True,
            initial_path=str(initial_path.relative_to(HERE)),initial_file_sha256=initial_sha,
            initial_state_sha256=ce['state_sha256'],
            local_forward=dict(rows=4,teacher_finite=True,student_finite=True,model_states_unchanged=True,
                original_int32_and_model_float32_logits_bitwise_equal=True),
            train_validation_source_id_overlap=0,train_validation_exact_ppi_overlap=0)
    jobs=[]
    # Seed-paired complete conditions; all ten fits share exactly the same budget.
    conditions=[('ce_g1','ce',1.),('kd_g1','kd',1.),('ce_ghalf','ce',.5),
                ('kd_ghalf','kd',.5),('ls01_g1','label_smoothing',1.)]
    for condition,variant,gamma in conditions:
        for seed in [301,302]:
            record=records[str(seed)]
            job=dict(id=f'e3_{condition}_s{seed}',condition=condition,
                train_path=record['train_path'],validation_path=str(validation_path.relative_to(HERE)),
                seed=seed,variant=variant,max_updates=60500,warmup_updates=605,
                eval_every=605,checkpoint_every=12100,batch_size=512,lr=.003,weight_decay=.0001,
                gamma=gamma,alpha=.5,temperature=1.,label_smoothing=.1 if variant=='label_smoothing' else 0.,
                jitter=True,selection_metric='uniform_macro_f1',
                initial_checkpoint=record['initial_path'],expected_initial_state_sha256=record['initial_state_sha256'])
            if variant=='kd':job.update(teacher_checkpoint=record['teacher_path'],teacher_seed=seed)
            jobs.append(job)
    limitations=[
        'Preparation only; no GPU or CPU optimization has been run.',
        'Five conditions x two paired seeds; all new CE/KD gamma1 fits are required matched controls.',
        'Historical Q1 fits used natural-F1 checkpoint selection and validation patience; they are references, not direct causal controls for this exact-budget campaign.',
        'All ten fits have 60500 updates=500 complete passes, warmup605=5 passes; no early stopping.',
        'Teacher remains the original matched gamma1 teacher for both student gamma conditions; this isolates student weighting, not teacher retraining.',
        'Q1 contains January-February-March; February validation is previously used development data and not a chronological blind holdout.',
        'E2 uses a much smaller label budget and a different validation split; do not pool E2/E3 absolute performance.',
        'Class counts are 807-5000, total61941; not 5000 per class.',
        'Preflight is throughput/pipeline only and has different warmup/horizon; its weights never initialize formal fits.',
        'Before formal training, root must check projected full-queue time against remaining budget; any reduced common update budget requires a new frozen protocol before fit start.',
        'No new job after07:30KST, optimizer stop07:45KST, recovery target08:00KST; external transfer/runtime release are root-supervised.',
    ]
    manifest=dict(created_utc=datetime.now(timezone.utc).isoformat(),purpose='Matched Q1 objective-weighting and KD discrimination; preparation only',
        dataset='google_q1matched5000',classes=classes,records=records,
        validation=dict(path=str(validation_path.relative_to(HERE)),file_sha256=validation_sha,rows=3933,
                        support=np.bincount(validation['y'],minlength=20).tolist(),source_file_copy_exact=True),
        original_source_sha256=sources,frozen_shared_sources=FROZEN_SOURCES,
        prepare_code_sha256=digest(Path(__file__)),dependencies=dependencies,optimizer_steps=0,
        runner_compatibility=dict(original_X_dtype='int32',original_id_dtype='uint32',
            tensor_input_dtype='float32',original_array_hashes_preserved=True,
            rationale='Original teacher hashes include int32 X and uint32 IDs. E3 loader preserves original arrays for identity checks; model input is explicitly float32. Frozen E2 sources remain unchanged.',
            actual_runner='train_campaign_e3.py',actual_runner_sha256=digest(HERE/'train_campaign_e3.py'),
            diff_path='e3_inputs/runner_compatibility.diff'),
        train_materialization='Arrays X/y/id/month are selected in the original ordered selection; file container is newly materialized, array identities match original teacher metadata.',
        limitations=limitations)
    dump(out/'manifest.json',manifest)
    expected={n:digest(HERE/n) for n in ['models.py','train_campaign_e3.py','prepare_e3.py']}
    expected.update({str(p.relative_to(HERE)):digest(p) for p in sorted(out.iterdir()) if p.is_file()})
    protocol=dict(name='E3_Q1_weighting_KD_exact_budget',created_utc=manifest['created_utc'],classes=classes,
        allowed_cuda_names=['T4','L4'],deadlines=DEADLINES,expected_sha256=expected,jobs=jobs,
        data_schema=dict(X='int32[N,3,30]',y='int64[N]',id='uint32[N]',model_input='float32'),
        planned_fits=10,training_budget=dict(updates_per_fit=60500,passes_per_fit=500,
            updates_per_pass=121,examples_per_fit=61941*500,total_updates=605000,
            exact_update_budget=True,early_stopping=False),
        preflight_gate='Do not launch formal queue until CE/KD100update throughput is reviewed by root. If projected queue exceeds six hours or remaining deadline, freeze a common smaller budget before any formal fit.',
        limitations=limitations)
    validate_protocol(protocol);dump(HERE/'protocol_e3.json',protocol)
    preflight_jobs=[]
    for j in jobs:
        if j['seed']==301 and j['condition'] in ['ce_g1','kd_g1']:
            preflight_jobs.append(dict(j,id=j['id']+'_preflight100',max_updates=100,warmup_updates=5,
                                       eval_every=100,checkpoint_every=100))
    preflight=dict(protocol,name='E3_CUDA_preflight_only',jobs=preflight_jobs,planned_fits=2,
                   training_budget=dict(updates_per_fit=100,maximum_total_updates=200,formal_fits=0),
                   scope='CUDA throughput and actual matched teacher/input loading; discard these fitted weights for formal experiments.')
    validate_protocol(preflight);dump(HERE/'protocol_e3_preflight.json',preflight)
    for relative,expected_sha in sources.items():
        assert digest(ROOT/relative)==expected_sha,'Original source changed: '+relative
    for name,expected_sha in FROZEN_SOURCES.items():assert digest(HERE/name)==expected_sha
    files=[HERE/n for n in ['models.py','train_campaign_e3.py','prepare_e3.py','protocol_e3.json','protocol_e3_preflight.json']]+sorted(p for p in out.iterdir() if p.is_file())
    hashes={str(p.relative_to(HERE)):digest(p) for p in files}
    bundle=HERE/'e3_bundle.zip'
    with zipfile.ZipFile(bundle,'w',zipfile.ZIP_DEFLATED) as archive:
        for path in files:archive.write(path,str(path.relative_to(HERE)))
        archive.writestr('bundle_hashes.json',json.dumps(hashes,sort_keys=True))
    with zipfile.ZipFile(bundle) as archive:
        assert archive.testzip() is None
        for name,expected_sha in hashes.items():
            import hashlib
            assert hashlib.sha256(archive.read(name)).hexdigest()==expected_sha
    bundle_manifest=dict(bundle=bundle.name,bytes=bundle.stat().st_size,sha256=digest(bundle),files=len(files),
        file_sha256=hashes,optimizer_steps=0,planned_fits=10,preflight_fits=2,formal_launch_authorized_by_this_script=False,
        original_sources_unchanged=True,frozen_shared_sources_unchanged=True,
        expected_2MiB_chunks=math.ceil(bundle.stat().st_size/(2*1024*1024)),
        cli_preflight='python train_campaign_e3.py --protocol protocol_e3_preflight.json --device cuda --output results_e3_preflight',
        cli_formal='python train_campaign_e3.py --protocol protocol_e3.json --device cuda --output results_e3')
    dump(HERE/'e3_bundle_manifest.json',bundle_manifest)
    print(json.dumps({k:v for k,v in bundle_manifest.items() if k!='file_sha256'},indent=2))


if __name__=='__main__':main()
