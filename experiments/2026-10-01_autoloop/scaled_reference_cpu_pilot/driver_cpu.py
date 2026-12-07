"""CPU reference evaluation of fixed n5000 teachers and seed42 CE/KD students."""
import json
from pathlib import Path
import statistics
import time
import numpy as np
import torch
import generalization_lab as g
import student_lab


def main():
    root = Path(__file__).resolve().parent
    out = root / 'scaled_reference'
    out.mkdir(exist_ok=True)
    assert not (out / 'summary.json').exists(), 'Keep the existing study intact'
    digest, read = g.runner.legacy.digest, lambda p: json.loads(p.read_text())
    torch.set_num_threads(2)
    teacher_name = 'Scale_T_refined_bn1_cosine_lr0.001'
    candidates = [(f'teacher{seed}',root / ('expanded_results' if seed == 42 else 'current_runtime_results/expanded'),
                   f'runs/seed{seed}_n5000/{teacher_name}') for seed in [42,43,44]]
    candidates += [(label,root/'current_runtime_results/expanded',f'runs/seed42_n5000/{name}') for label,name in
        [('student_ce','Followup_b128_ce_a0p5'),('student_kd','Followup_b128_public5000_a0p5')]]
    sources = {'202503':root.parent/'2026-10-01_width/evaluation_202503.npz',
               **{month:root.parent/f'2026-09-30_a100/prepared/evaluation_{month}.npz' for month in ['202504','202505']}}
    reference = root/'current_runtime_results/expanded/runs/seed42_n200/Transfer_P_domain_public/generalization'
    for month,path in sources.items():
        assert digest(path) == read(reference/f'evaluation_{month}/plan.json')['evaluation_sha256']
    validation = root/'data/validation.npz'
    with np.load(validation,allow_pickle=False) as a:
        val = dict(a)
    assert len(val['y']) == 4000 and np.array_equal(np.bincount(val['y']),[200]*20)
    plan = dict(candidates=[dict(label=label,work=str(work),run_dir=directory) for label,work,directory in candidates],
        evaluation_sha256={month:digest(p) for month,p in sources.items()},validation_sha256=digest(validation),
        source_sha256={Path(p).name:digest(p) for p in [__file__,g.__file__,student_lab.__file__,g.teacher_lab.__file__,g.runner.__file__,g.runner.legacy.__file__]},
        device='cpu',torch_version=torch.__version__,threads=2,batch=1024,
        selection='Fixed n5000 teachers (three seeds) and paired seed42 CE/KD students; February-trained checkpoints unchanged',
        limitation='March-April-May previously observed; descriptive reference evaluation only. Students have one seed; no significance claim.')
    g.runner.atomic_json(out/'plan.json',plan)
    rows, baseline_checks = [], []
    for label,work,directory in candidates:
        manifest = read(work/'data_manifest.json')
        model,config,record = g.load_run(work,directory)
        assert config['budget'] == 5000 and record['source_hashes']['validation'] == digest(validation)
        for name,module in [('runner',g.runner),('legacy',g.runner.legacy),('teacher_lab',g.teacher_lab)]:
            assert record['source_hashes'][name] == digest(module.__file__)
        if config['model'] not in ['M1','M2']:
            assert record['source_hashes']['student_lab'] == digest(student_lab.__file__)
        train = root/'data'/f'train_seed{config["seed"]}.npz'
        assert digest(train) == record['source_hashes']['train']
        with np.load(train,allow_pickle=False) as a:
            development = set(a['id'].tolist()) | set(val['id'].tolist())
        val_pred = g.scores(model,val['X'],config,'cpu').argmax(1).numpy()
        f1 = g.runner.metrics(val['y'],val_pred)['macro_f1']
        check = dict(candidate=label,cpu_f1=f1,saved_gpu_f1=record['val']['macro_f1'])
        baseline_checks.append(check)
        print('CPU_BASELINE_CHECK',json.dumps(check),flush=True)
        assert abs(f1-record['val']['macro_f1']) < 1e-12, 'Inspect CPU/GPU validation prediction difference before reference evaluation'
        for month,source in sources.items():
            started = time.perf_counter()
            with np.load(source,allow_pickle=False) as a:
                raw = dict(a)
            labels = g.labels_for(raw,manifest)
            assert np.char.startswith(raw['date'],month).all()
            assert len(np.unique(raw['id'])) == len(labels) and not set(raw['id'].tolist()) & development
            pred = g.scores(model,raw['X'],config,'cpu').argmax(1).numpy()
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
    main()
