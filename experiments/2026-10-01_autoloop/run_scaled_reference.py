"""A100 reference evaluation of fixed n5000 teachers and seed42 CE/KD students."""
import argparse
import json
from pathlib import Path
import statistics
import time
import numpy as np
import torch
import generalization_lab as g
import student_lab


def main(root):
    root = root.resolve()
    out = root / 'scaled_reference'
    out.mkdir(exist_ok=True)
    assert not (out / 'summary.json').exists(), 'Keep the existing study intact'
    digest, read = g.runner.legacy.digest, lambda p: json.loads(p.read_text())
    torch.set_num_threads(2)
    assert torch.cuda.is_available() and 'A100' in torch.cuda.get_device_name(0)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    teacher_name = 'Scale_T_refined_bn1_cosine_lr0.001'
    candidates = [(f'teacher{seed}',root / 'expanded',
                   f'runs/seed{seed}_n5000/{teacher_name}') for seed in [42,43,44]]
    candidates += [(label,root/'expanded',f'runs/seed42_n5000/{name}') for label,name in
        [('student_ce','Followup_b128_ce_a0p5'),('student_kd','Followup_b128_public5000_a0p5')]]
    sources = {month:root/f'evaluation/evaluation_{month}.npz' for month in ['202503','202504','202505']}
    reference = root/'expanded/runs/seed42_n200/Transfer_P_domain_public/generalization'
    for month,path in sources.items():
        assert digest(path) == read(reference/f'evaluation_{month}/plan.json')['evaluation_sha256']
    validation = root/'expanded/validation.npz'
    with np.load(validation,allow_pickle=False) as a:
        val = dict(a)
    assert len(val['y']) == 4000 and np.array_equal(np.bincount(val['y']),[200]*20)
    plan = dict(candidates=[dict(label=label,work=str(work),run_dir=directory) for label,work,directory in candidates],
        evaluation_sha256={month:digest(p) for month,p in sources.items()},validation_sha256=digest(validation),
        source_sha256={Path(p).name:digest(p) for p in [__file__,g.__file__,student_lab.__file__,g.teacher_lab.__file__,g.runner.__file__,g.runner.legacy.__file__]},
        device='cuda',torch_version=torch.__version__,gpu=torch.cuda.get_device_name(0),threads=2,batch=1024,
        selection='Fixed n5000 teachers (three seeds) and paired seed42 CE/KD students; February-trained checkpoints unchanged',
        limitation='March-April-May previously observed; descriptive reference evaluation only. Students have one seed; no significance claim.')
    g.runner.atomic_json(out/'plan.json',plan)
    rows, baseline_checks = [], []
    for label,work,directory in candidates:
        manifest = read(work/'data_manifest.json')
        model,config,record = g.load_run(work,directory,'cuda')
        assert config['budget'] == 5000 and record['source_hashes']['validation'] == digest(validation)
        for name,module in [('runner',g.runner),('legacy',g.runner.legacy),('teacher_lab',g.teacher_lab)]:
            assert record['source_hashes'][name] == digest(module.__file__)
        if config['model'] not in ['M1','M2']:
            assert record['source_hashes']['student_lab'] == digest(student_lab.__file__)
        train = root/'expanded'/f'train_seed{config["seed"]}.npz'
        assert digest(train) == record['source_hashes']['train']
        with np.load(train,allow_pickle=False) as a:
            development = set(a['id'].tolist()) | set(val['id'].tolist())
        val_pred = g.scores(model,val['X'],config,'cuda').argmax(1).numpy()
        f1 = g.runner.metrics(val['y'],val_pred)['macro_f1']
        check = dict(candidate=label,recomputed_f1=f1,saved_gpu_f1=record['val']['macro_f1'])
        baseline_checks.append(check)
        print('GPU_BASELINE_CHECK',json.dumps(check),flush=True)
        assert abs(f1-record['val']['macro_f1']) < 1e-12, 'Inspect validation prediction difference before reference evaluation'
        for month,source in sources.items():
            started = time.perf_counter()
            with np.load(source,allow_pickle=False) as a:
                raw = dict(a)
            labels = g.labels_for(raw,manifest)
            assert np.char.startswith(raw['date'],month).all()
            assert len(np.unique(raw['id'])) == len(labels) and not set(raw['id'].tolist()) & development
            pred = g.scores(model,raw['X'],config,'cuda').argmax(1).numpy()
            result = dict(candidate=label,month=month,rows=len(labels),metrics=g.known_metrics(labels,pred),
                checkpoint_sha256=record['checkpoint_sha256'],seconds=time.perf_counter()-started)
            predictions = out/f'{label}_{month}_predictions.npz'
            np.savez_compressed(predictions,id=raw['id'],y=labels,pred=pred)
            result['predictions_sha256']=digest(predictions)
            rows.append(result)
            g.runner.atomic_json(out/'progress.json',dict(status='running',rows=rows,baseline_checks=baseline_checks))
            print('SCALED_REFERENCE_RESULT',json.dumps(dict(candidate=label,month=month,
                f1=result['metrics']['natural']['macro_f1'],seconds=result['seconds'])),flush=True)
        assert digest(work/directory/'best.pt') == record['checkpoint_sha256']
        del model
    assert len(rows) == 15
    monthly = {}
    for month in sources:
        scores={r['candidate']:r['metrics']['natural']['macro_f1'] for r in rows if r['month']==month}
        teachers=[scores[f'teacher{s}'] for s in [42,43,44]]
        monthly[month]=dict(teacher_mean=statistics.mean(teachers),teacher_sd=statistics.stdev(teachers),
            student_ce=scores['student_ce'],student_kd=scores['student_kd'],student_kd_minus_ce=scores['student_kd']-scores['student_ce'])
    summary=dict(status='stage_complete',plan=plan,rows=rows,baseline_checks=baseline_checks,monthly=monthly,
                 original_checkpoints_unchanged=True)
    g.runner.atomic_json(out/'summary.json',summary)
    g.runner.atomic_json(out/'progress.json',dict(status='stage_complete',completed=len(rows)))
    print('SCALED_REFERENCE_COMPLETE',json.dumps(monthly),flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    main(parser.parse_args().root)
