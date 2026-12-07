"""Current teacher and two students: identical CPU inputs and calibrated MSP policy."""
import argparse
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
import time
import numpy as np
import torch
import runner
import generalization_lab as g
import student_selective_encoding as selective
from benchmark_encoding_fusion import PredictionPolicy
from run_one_second_input import crop
from run_frozen_rejector import read_npz
from run_deadline_teacher_ensemble import VALIDATION_SHA

READ=lambda p:json.loads(Path(p).read_text())
ANCHORS={'teacher':'150dfa7755058ae3fbaa80c6d429f61580c617ea290dbd3eaf77ffe2cb85075e',
    'plain_student':'14668d9ce362132999aca5a6e0b871692f90cca4227c87f310e6f02c780d3fdd',
    'encoded_student':'ebac6df4afbe0922a90c59fe095637757b301d97fc6c03282c112cdaf699fe2f'}


def references(root):
    previous=READ(root/'cross_period_quic22/references.json')['models']
    refs={role:dict(next(r for r in previous if r['label']==label)) for role,label in [('teacher','teacher_1000ms'),('encoded_student','clean_trainable')]}
    study=READ(root/'deadline_student_distillation/summary.json');assert study['status']=='stage_complete'
    r=next(r for r in study['rows'] if r['config']['name']=='Deadline_student_KD_new')
    refs['plain_student']=dict(run_dir=r['run_dir'],checkpoint_sha256=r['record']['checkpoint_sha256'],calibration=r['calibration'])
    for role,ref in refs.items():
        ref['run_dir']=str(root/Path(ref['run_dir']).relative_to('/content/quic_autoloop_20261001'))
        assert ref['checkpoint_sha256']==ANCHORS[role]
        assert runner.legacy.digest(Path(ref['run_dir'])/'best.pt')==ANCHORS[role]
        path=Path(ref['run_dir'])/'validation_predictions.npz'
        if 'validation_predictions_sha256' in ref:assert runner.legacy.digest(path)==ref['validation_predictions_sha256']
        ref['validation_predictions_sha256']=runner.legacy.digest(path)
    return refs


def pool_indices(y):
    rng=np.random.default_rng(20261019)
    indices=np.concatenate([rng.choice(np.flatnonzero(y==k),25,replace=False) for k in range(20)])
    rng.shuffle(indices)
    assert len(np.unique(indices))==500 and np.array_equal(np.bincount(y[indices]),[25]*20)
    return indices


def batch_indices(iteration,batch,size):
    return (np.arange(batch)+iteration*batch)%size


def child(root,role,batch,disable_nnpack=False):
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    refs=references(root);ref=refs[role];run=Path(ref['run_dir'])
    source=root/'expanded/validation.npz';assert runner.legacy.digest(source)==VALIDATION_SHA
    data=read_npz(source);indices=pool_indices(data['y']);raw=data['X'][indices]
    saved=read_npz(run/'validation_predictions.npz');assert np.array_equal(saved['y'],data['y'])
    before_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    with selective.enabled():model,config,record=g.load_run(run.parents[2],run,'cpu')
    assert record['checkpoint_sha256']==ref['checkpoint_sha256'];model.requires_grad_(False)
    temperature=ref['calibration']['temperature'];threshold=ref['calibration']['rejection_threshold']
    policy=PredictionPolicy([model],[temperature],threshold).eval()
    predictions,confidences,accepted=[],[],[]
    with torch.inference_mode():
        for start in range(0,len(raw),batch):
            x=torch.from_numpy(runner.clip(crop(raw[start:start+batch])[0]))
            pred,conf,accept=policy(x)
            assert torch.isfinite(conf).all()
            predictions.extend(pred.tolist());confidences.extend(conf.tolist());accepted.extend(accept.tolist())
    assert np.array_equal(predictions,saved['pred'][indices]),'CPU/A100 prediction difference: inspect before timing'
    assert np.array_equal(accepted,np.asarray(confidences)>=threshold)
    warmups,samples=(100,500) if batch==1 else (20,100)
    prep,inference,total=[],[],[]
    with torch.inference_mode():
        for iteration in range(warmups+samples):
            rows=raw[batch_indices(iteration,batch,len(raw))]
            start=time.perf_counter_ns()
            x=torch.from_numpy(runner.clip(crop(rows)[0]))
            prepared=time.perf_counter_ns();policy(x);finished=time.perf_counter_ns()
            if iteration>=warmups:
                prep.append((prepared-start)/1e6);inference.append((finished-prepared)/1e6);total.append((finished-start)/1e6)
    assert runner.legacy.digest(run/'best.pt')==ref['checkpoint_sha256']
    percentiles=lambda a:dict(p50_ms=float(np.percentile(a,50)),p95_ms=float(np.percentile(a,95)))
    unit=1024**2 if sys.platform=='darwin' else 1024
    result=dict(role=role,batch=batch,threads=1,interop_threads=1,nnpack_enabled=not disable_nnpack,precision='FP32',name=config['name'],checkpoint_sha256=ref['checkpoint_sha256'],
        checkpoint_bytes=(run/'best.pt').stat().st_size,parameters=sum(p.numel() for p in model.parameters()),
        preprocessing=percentiles(prep),inference=percentiles(inference),total=percentiles(total),
        mean_total_ms=float(np.mean(total)),flows_per_second=batch*1000/float(np.mean(total)),
        peak_process_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/unit,pre_model_peak_rss_mib=before_rss/unit,
        warmups=warmups,samples=samples,validation_sha256=VALIDATION_SHA,validation_predictions_sha256=ref['validation_predictions_sha256'],
        temperature=temperature,threshold=threshold,cpu_a100_label_agreement_rows=len(predictions),
        platform=platform.platform(),machine=platform.machine(),processor=platform.processor(),torch_version=torch.__version__,numpy_version=np.__version__,
        note='Fresh process. Balanced500-flow February pool, same deterministic input order per model/batch. Timed raw1s crop+clip+tensor conversion+internalencoding+model+temperature/MSP/rejection. Excludes packet waiting/capture, imports/model loading, input-pool selection and output serialization. RSS includes imports/loading/validation parity/timing, not model-only memory.')
    out=root/'deadline_current_cpu_cost'
    if disable_nnpack:out=out/'nnpack_off'
    out.mkdir(exist_ok=True)
    np.savez_compressed(out/f'{role}_b{batch}_timings.npz',preprocessing_ms=prep,inference_ms=inference,total_ms=total,
        pool_indices=indices,id=data['id'][indices],y=data['y'][indices],pred=predictions,confidence=confidences,accepted=accepted)
    runner.atomic_json(out/f'{role}_b{batch}.json',result)
    print(json.dumps(result),flush=True)


def main(root,disable_nnpack=False):
    out=root/'deadline_current_cpu_cost'
    if disable_nnpack:
        assert READ(out/'nnpack_diagnostic.json')['status']=='stage_complete'
        out=out/'nnpack_off'
    out.mkdir(exist_ok=False)
    refs=references(root)
    plan=dict(models=refs,validation_sha256=VALIDATION_SHA,selection='Seed20261019,25 distinct February flows per class, shuffled once; reused by all six sessions.',
        batches=[1,64],threads=1,nnpack_enabled=not disable_nnpack,precision='FP32',batch1=dict(warmups=100,samples=500),batch64=dict(warmups=20,samples=100),
        sessions=6,new_fits=0,policy='Existing February temperature and MSP threshold; same PredictionPolicy used by earlier fusion benchmarks. No recalibration or entropy policy timing.',
        source_sha256={Path(p).name:runner.legacy.digest(p) for p in [__file__,g.__file__,runner.__file__,runner.legacy.__file__,selective.__file__,
            __import__('benchmark_encoding_fusion').__file__,__import__('run_one_second_input').__file__,__import__('student_teacher_encoding').__file__,
            __import__('student_trainable_encoding').__file__,__import__('student_width4').__file__]},
        scope='One fresh sequential process per model/batch on the local Mac. Environment benchmark; not target-device deployment latency. Keep raw samples; no repeats unless measurement instability or correctness concern requires investigation.')
    runner.atomic_json(out/'plan.json',plan);results=[]
    for batch,roles in [(1,['teacher','plain_student','encoded_student']),(64,['encoded_student','plain_student','teacher'])]:
        for role in roles:
            runner.atomic_json(out/'progress.json',dict(status='running',role=role,batch=batch,completed=len(results)))
            command=[sys.executable,str(Path(__file__).resolve()),'--root',str(root),'--role',role,'--batch',str(batch)]
            if disable_nnpack:command.append('--disable-nnpack')
            completed=subprocess.run(command,
                env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1'),text=True,capture_output=True)
            (out/f'{role}_b{batch}.log').write_text(completed.stdout+completed.stderr)
            if completed.returncode:
                runner.atomic_json(out/'progress.json',dict(status='failed',role=role,batch=batch,exit_code=completed.returncode,completed=len(results)))
                raise RuntimeError(completed.stderr)
            result=READ(out/f'{role}_b{batch}.json');results.append(result)
            print('CURRENT_CPU_RESULT',json.dumps({k:result[k] for k in ['role','batch','total','flows_per_second','peak_process_rss_mib']}),flush=True)
    assert len({(r['platform'],r['torch_version']) for r in results})==1
    for role in ANCHORS:
        a=read_npz(out/f'{role}_b1_timings.npz');b=read_npz(out/f'{role}_b64_timings.npz')
        for key in ['pool_indices','id','y','pred']:assert np.array_equal(a[key],b[key])
        np.testing.assert_allclose(a['confidence'],b['confidence'],rtol=2e-5,atol=2e-6)
        if disable_nnpack:
            for batch,current in [(1,a),(64,b)]:
                previous=read_npz(root/f'deadline_current_cpu_cost/{role}_b{batch}_timings.npz')
                for key in ['pool_indices','id','y','pred']:assert np.array_equal(current[key],previous[key])
                np.testing.assert_allclose(current['confidence'],previous['confidence'],rtol=2e-5,atol=2e-6)
    runner.atomic_json(out/'summary.json',dict(status='stage_complete',plan=plan,results=results,
        artifacts={p.name:runner.legacy.digest(p) for p in out.glob('*_timings.npz')}))
    runner.atomic_json(out/'progress.json',dict(status='stage_complete',completed=len(results)))
    print('DEADLINE_CURRENT_CPU_COMPLETE',len(results),flush=True)


def self_check():
    y=np.repeat(np.arange(20),200);indices=pool_indices(y)
    assert np.array_equal(indices,pool_indices(y))
    assert np.array_equal(batch_indices(7,64,500),np.r_[np.arange(448,500),np.arange(12)])
    assert np.array_equal(np.sort(np.concatenate([batch_indices(i,1,500) for i in range(100,600)])),np.arange(500))
    print('PASS:balanced deterministic pool, wraparound batches and exact500-row timed single-flow coverage')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path);p.add_argument('--role',choices=list(ANCHORS));p.add_argument('--batch',type=int,choices=[1,64]);p.add_argument('--disable-nnpack',action='store_true');p.add_argument('--self-check',action='store_true');a=p.parse_args()
    if a.self_check:self_check()
    elif not a.root:p.error('--root required')
    elif a.role:
        with torch.backends.nnpack.flags(enabled=not a.disable_nnpack):child(a.root.resolve(),a.role,a.batch,a.disable_nnpack)
    else:main(a.root.resolve(),a.disable_nnpack)
