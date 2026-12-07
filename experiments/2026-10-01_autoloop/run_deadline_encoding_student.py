"""One matched continuation with frozen teacher input embeddings."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import tempfile
import numpy as np
import torch
import runner
import student_lab as s
import student_width4
import student_teacher_encoding as encoding
import generalization_lab as g
import run_student_outlier_exposure as oe
from run_deadline_student_distillation import materialize, READ
from run_deadline_teacher_ensemble import candidates,HISTORICAL_SHA,EXCLUSIONS_SHA,evaluate_scores
from run_teacher_outlier_exposure import MONTH_HASHES
from run_frozen_rejector import read_npz
from run_monthly_open_set import input_keys


def benchmark_one(work,run):
    # Native benchmark writes its receipt beside the checkpoint; isolate that write from completed runs.
    with tempfile.TemporaryDirectory() as tmp:
        target=Path(tmp)
        for name in ['best.pt','config.json','metrics.json']:shutil.copyfile(run/name,target/name)
        with encoding.enabled():g.benchmark_cpu(work,target)


def benchmark_comparison(root,report,work,baseline,candidate):
    results=[];runs={'mean':baseline['run_dir'],'encoded':candidate['run_dir']}
    for repeat in range(3):
        for name in (['mean','encoded'] if repeat%2==0 else ['encoded','mean']):
            output=subprocess.check_output([sys.executable,str(Path(__file__).resolve()),'--benchmark-run',runs[name],'--work',str(work)],
                env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1'),text=True)
            result=json.loads(output.strip().splitlines()[-1]);results.append(dict(repeat=repeat,role=name,**result))
            print('ENCODING_CPU_RUN',json.dumps(dict(role=name,repeat=repeat,inference=result['inference'])),flush=True)
    medians={name:{key:statistics.median(x['inference'][key] for x in results if x['role']==name) for key in ['p50_ms','p95_ms']} for name in runs}
    runner.atomic_json(report/'cpu_comparison.json',dict(results=results,median_inference=medians,
        ratio={key:medians['encoded'][key]/medians['mean'][key] for key in ['p50_ms','p95_ms']},
        note='Same Colab CPU, 1thread, batch1FP32, fresh process per repeat. No packet waiting/capture; not target-device deployment latency.'))


def main(root):
    root = root.resolve(); report = root/'deadline_encoding_student'; work = report/'work'
    work.mkdir(parents=True, exist_ok=True)
    previous = READ(root/'deadline_student_distillation/summary.json')
    ensemble = READ(root/'deadline_teacher_ensemble/summary.json')
    assert previous['status'] == ensemble['status'] == 'stage_complete'
    reference = next(r for r in previous['rows'] if r['config']['name'] == 'Deadline_student_KD_new')
    initial_path = Path(previous['plan']['initial_checkpoint'])
    assert runner.legacy.digest(initial_path) == reference['config']['continuation_checkpoint_sha256']
    old_work = root/'deadline_student_distillation/work'
    for name in ['train_seed42.npz', 'validation.npz', 'january_rejector_train.npz', 'data_manifest.json']:
        source = old_work/name; target = work/name
        if name.endswith('.npz'):
            assert runner.legacy.digest(source) == previous['plan']['inputs'][name]['cropped_sha256']
        if target.exists(): assert runner.legacy.digest(target) == runner.legacy.digest(source)
        else: shutil.copyfile(source, target)
    manifest = READ(work/'data_manifest.json'); runner.legacy.CLASSES = manifest['classes']
    selected = candidates(root)[:1]
    assert [m['checkpoint_sha256'] for m in selected] == [m['checkpoint_sha256'] for m in ensemble['plan']['members'][:1]]
    hashes = {**MONTH_HASHES, '202410': HISTORICAL_SHA}; evaluation_inputs = {}
    for month, sha in hashes.items():
        source = root/f'evaluation/open_set_{month}.npz'; assert runner.legacy.digest(source) == sha
        evaluation_inputs[month] = materialize(source, report/f'evaluation/open_set_{month}_1000ms.npz')
    exclusions_path = root/'deadline_teacher_ensemble/historical_exclusions.json'
    assert runner.legacy.digest(exclusions_path) == EXCLUSIONS_SHA
    exclusions = READ(exclusions_path)
    paths = [Path(__file__), Path(oe.__file__), Path(s.__file__), Path(s.teacher_lab.__file__), Path(g.__file__),
        Path(runner.__file__), Path(runner.legacy.__file__), Path(student_width4.__file__), Path(encoding.__file__),
        Path(__import__('run_deadline_student_distillation').__file__), Path(__import__('run_deadline_teacher_ensemble').__file__),
        Path(__import__('run_one_second_input').__file__), Path(__import__('run_monthly_open_set').__file__),
        Path(__import__('analyze_matched_coverage').__file__), initial_path, exclusions_path,
        *[work/name for name in ['data_manifest.json', 'train_seed42.npz', 'validation.npz', 'january_rejector_train.npz']],
        *[Path(m['run_dir'])/'best.pt' for m in selected]]
    identity = {str(p.relative_to(root)) if p.is_relative_to(root) else p.name: runner.legacy.digest(p) for p in paths}
    base = {k:v for k,v in reference['config'].items() if not k.startswith('teacher_')}
    base.update(continuation_driver_sha256=runner.legacy.digest(__file__))
    with encoding.enabled():
        configs=[s.settings(dict(base,name='Deadline_student_encoding',input_encoding='frozen_teacher',encoding_variant_sha256=encoding.source_sha256()))]
    plan=dict(configs=configs,source_and_data_sha256=identity,evaluation_inputs=evaluation_inputs,
        initial_checkpoint=str(initial_path),teacher=ensemble['plan']['members'][0],
        baseline_run=reference['run_dir'],baseline_checkpoint_sha256=reference['record']['checkpoint_sha256'],
        protocol='One20epoch continuation using the unchanged OE training helper, fixed teacher raw logit targets, same January100kknown+10koutside, same initial convolution and mean-head weights. Frozen size/IPT embedding tables from the same teacher feed an additional zero-initialized32to128 convolution alongside the original first convolution.',
        architecture='Preserve continuous inputs and mean pooling. Add32 teacher embedding/direction channels through a bias-free kernel5 convolution. Frozen embedding weights32020; added trainable weights20480; total355112.',
        checkpoint_selection=previous['plan']['checkpoint_selection'],
        calibration='1000msFebruaryvalidation fits temperature and90%knownretentionthreshold, fixed across allfour cohorts.',
        cpu_benchmark='Three fresh processes per model, batch1FP32,1thread,100warmup+500timed rows; alternate order, same first64croppedFebruaryrows. Colab CPU, not target deployment device.',
        limitations=['Single-seed adaptive sameCESNET comparison; previously observed evaluation months, not independent validation.',
            'Previously KD-trained initialization. Encoding, frozen teacher knowledge and extra20480trainable weights change together; an improvement would require a matched-capacity encoding control.',
            ensemble['plan']['limitations'][1]])
    if (report/'plan.json').exists(): assert READ(report/'plan.json') == plan
    else: runner.atomic_json(report/'plan.json', plan)
    assert torch.cuda.is_available() and 'A100' in torch.cuda.get_device_name(0)
    torch.set_num_threads(2); torch.backends.cudnn.benchmark=False; torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    raw,val,tx,vx,ty,vy = runner.training_data(work,42,5000,'cuda')
    negative_data = read_npz(work/'january_rejector_train.npz'); mask = negative_data['y'] < 0
    assert len(raw['y']) == 100000 and len(val['y']) == 4000 and mask.sum() == 10000
    assert np.char.startswith(raw['date'],'202501').all() and np.char.startswith(val['date'],'202502').all()
    assert np.char.startswith(negative_data['date'][mask],'202501').all()
    assert all(not np.intersect1d(negative_data['id'][mask], a['id']).size for a in [raw,val])
    negative = torch.from_numpy(runner.clip(negative_data['X'][mask])).cuda()
    negative_keys=input_keys(negative_data['X'][mask]);member=selected[0];run=Path(member['run_dir'])
    teacher,_,record=g.load_run(run.parents[2],run,'cuda');teacher.requires_grad_(False)
    assert record['checkpoint_sha256']==member['checkpoint_sha256']
    targets,_=s.teacher_targets(teacher,tx);frozen_encoding=encoding.teacher_state(teacher)
    target_meta=dict(teacher_sha256=member['checkpoint_sha256'],shape=list(targets.shape),
        logits_sha256=hashlib.sha256(targets.cpu().numpy().astype('<f4').tobytes()).hexdigest(),
        training_ids_sha256=hashlib.sha256(raw['id'].astype('<u4').tobytes()).hexdigest(),
        encoding_tensors={k:dict(shape=list(v.shape),sha256=hashlib.sha256(v.numpy().tobytes()).hexdigest()) for k,v in frozen_encoding.items()})
    assert target_meta['logits_sha256']==previous['targets']['new']['logits_sha256']
    assert target_meta['training_ids_sha256']==previous['targets']['new']['training_ids_sha256']
    runner.atomic_json(report/'targets.json',target_meta)
    original_initial=torch.load(initial_path,weights_only=True,map_location='cpu');initial=encoding.extend_state(original_initial,frozen_encoding)
    with encoding.enabled():
        old=s.make_model(reference['config']).cuda();old.load_state_dict(original_initial,strict=True)
        new=s.make_model(configs[0]).cuda();new.load_state_dict(initial,strict=True)
        for split,x in [('validation',vx),('train_probe',tx[:128])]:
            left=runner.logits(old,x);right=runner.logits(new,x)
            assert torch.equal(left,right),'Initial encoding logits differ on '+split
        initial_agreement=dict(validation_rows=len(vx),train_probe_rows=128,exact_logits=True,added_encoding_weights_zero=True,teacher_encoding_probe_rows=128)
        encoding.verify_encoding(new,teacher,tx[:128]);del teacher
        runner.atomic_json(report/'initial_agreement.json',initial_agreement)
        del old,new
    print('ENCODING_INITIAL_AGREEMENT',json.dumps(initial_agreement),flush=True)
    rows=[]
    names=READ(root/'evaluation/open_set_manifest.json')['app_names']
    with encoding.enabled():
        for config in configs:
            runner.atomic_json(report/'progress.json',dict(status='training',current=config['name'],completed=len(rows)))
            record=oe.train(work,config,initial,(tx,ty,vx,vy,negative),targets,identity)
            record['selection']=plan['checkpoint_selection']; out=runner.output_dir(work,config); runner.atomic_json(out/'metrics.json',record)
            assert record['inference_parameters']==355112
            stored=torch.load(out/'best.pt',weights_only=True,map_location='cpu')
            assert all(torch.equal(stored[k],v) for k,v in frozen_encoding.items()),'Frozen teacher tables changed'
            del stored
            months={}; calibration=None
            for month in hashes:
                runner.atomic_json(report/'progress.json',dict(status='evaluating',current=dict(model=config['name'],month=month),completed=len(rows)))
                path=report/f'evaluation/open_set_{month}_1000ms.npz'; data=read_npz(path)
                assert not np.intersect1d(data['id'],negative_data['id'][mask]).size
                result=g.evaluate(work,out,path,variants=['baseline'],save_predictions=True)
                directory=out/'generalization'/path.stem; cal=READ(directory/'calibration.json')
                if calibration is None: calibration=cal
                else: assert cal==calibration
                pred=read_npz(directory/'baseline_predictions.npz')
                assert all(np.array_equal(pred[k],data[k]) for k in ['id','y'])
                masks={'all':np.ones(len(data['y']),bool),'without_exact_negative_training_inputs':~np.isin(input_keys(data['X']),negative_keys)}
                if month=='202410': masks['without_prior_exact_development_inputs']=~np.isin(data['id'],exclusions['matched_ids'])
                groups=evaluate_scores(data,pred['pred'],pred['confidence'],cal['rejection_threshold'],names,masks)
                months[month]=dict(results=result,groups=groups)
                a=groups['all'];print('ENCODING_STUDENT_MONTH',json.dumps(dict(label=config['name'],month=month,f1=a['metrics']['natural']['macro_f1'],operating=a['operating'],named_far=a['breakdown']['named_unknown_apps']['accept_rate'])),flush=True)
            rows.append(dict(config=config,record=record,run_dir=str(out),calibration=calibration,months=months))
            runner.atomic_json(report/'summary.json',dict(status='running',plan=plan,targets=target_meta,rows=rows))
    assert len(rows)==1
    runner.atomic_json(report/'progress.json',dict(status='cpu_benchmark',completed=1))
    benchmark_comparison(root,report,work,reference,rows[0])
    runner.atomic_json(report/'summary.json',dict(status='stage_complete',plan=plan,targets=target_meta,rows=rows,cpu_comparison_sha256=runner.legacy.digest(report/'cpu_comparison.json')))
    runner.atomic_json(report/'progress.json',dict(status='stage_complete',completed=1))
    print('ENCODING_STUDENT_COMPLETE',1,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path);parser.add_argument('--benchmark-run',type=Path);parser.add_argument('--work',type=Path);args=parser.parse_args()
    if args.benchmark_run and args.work:benchmark_one(args.work.resolve(),args.benchmark_run.resolve())
    elif args.root:main(args.root)
    else:parser.error('--root or --benchmark-run with --work required')
