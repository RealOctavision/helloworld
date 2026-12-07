"""Evaluate all fifteen frozen candidates on reserved February source IDs."""
import argparse
import json
from pathlib import Path
import statistics
import numpy as np
import torch
import generalization_lab as g
import student_lab
from run_size_augmentation import VARIANTS


def candidates(root):
    read = lambda p: json.loads(p.read_text())
    result = []
    for seed in [42,43,44]:
        study = root/f'scaled_size_mixture/seed{seed}'
        summary = read(study/'summary.json')
        assert summary['status'] == 'stage_complete'
        for row in summary['rows']:
            assert row['role'] in ['clean','mix25'] and row['config']['seed'] == seed
            result.append(dict(label=f'teacher_{row["role"]}_{seed}',group='teacher_'+row['role'],
                seed=seed,work=str(study/row['role']),run_dir=row['run_dir'],sha256=row['checkpoint_sha256']))
    summary = read(root/'student_scale_confirmation/summary.json')
    assert summary['status'] == 'stage_complete'
    for row in summary['rows']:
        seed = row['config']['seed']; role = {'M3':'ce','M5':'kd'}[row['config']['model']]
        result.append(dict(label=f'original_student_{role}_{seed}',group='original_student_'+role,
            seed=seed,work=str(root/'expanded'),run_dir=row['run_dir'],sha256=row['checkpoint_sha256']))
    summary = read(root/'robust_teacher_distillation/seed42/summary.json')
    assert summary['status'] == 'stage_complete'
    for row in summary['rows']:
        assert row['config']['seed'] == 42
        result.append(dict(label='fresh_student_'+row['role'],group='fresh_student_'+row['role'],
            seed=42,work=str(root/'expanded'),run_dir=row['run_dir'],sha256=row['checkpoint_sha256']))
    assert len(result) == len({x['label'] for x in result}) == 15
    assert {x['group'] for x in result} == {'teacher_clean','teacher_mix25','original_student_ce',
        'original_student_kd','fresh_student_ce','fresh_student_kd_clean','fresh_student_kd_mix25'}
    return result


def main(root):
    root = root.resolve(); source = root/'february_holdout'; report = root/'february_reserved_evaluation'
    read = lambda p: json.loads(p.read_text())
    digest = g.runner.legacy.digest
    manifest = read(source/'data_manifest.json')
    assert manifest['status'] == 'reserved_not_evaluated'
    assert manifest['candidate_policy']['expected_candidates'] == 15 and manifest['candidate_policy']['report_all']
    data_path = source/'february_reserved.npz'
    assert digest(data_path) == manifest['npz_sha256'] == 'b87dc56c89be538d1a9bc79c0cc3239a2360f35e677488eafac1f1d246734298'
    selected = candidates(root)
    for item in selected:
        out = Path(item['run_dir']); work = Path(item['work']); record = read(out/'metrics.json')
        assert record['status'] == 'complete' and record['checkpoint_sha256'] == item['sha256'] == digest(out/'best.pt')
        assert record['config']['seed'] == item['seed'] and record['config']['budget'] == 5000
        assert read(work/'data_manifest.json')['classes'] == manifest['classes']
        for key,module in [('runner',g.runner),('legacy',g.runner.legacy),('teacher_lab',g.teacher_lab)]:
            assert record['source_hashes'][key] == digest(module.__file__)
        if record['config']['model'] == 'M3' or record['config']['model'] == 'M5':
            assert record['source_hashes']['student_lab'] == digest(student_lab.__file__)
        for key,path in [('train',work/f'train_seed{item["seed"]}.npz'),('validation',work/'validation.npz')]:
            assert record['source_hashes'][key] == digest(path)
        item['config'] = record['config']
        item['metrics_sha256'] = digest(out/'metrics.json')
    assert torch.cuda.is_available() and 'A100' in torch.cuda.get_device_name(0)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    plan = dict(candidates=selected,variants=VARIANTS,data_sha256=manifest['npz_sha256'],
        manifest_sha256=digest(source/'data_manifest.json'),torch_version=torch.__version__,gpu=torch.cuda.get_device_name(0),
        source_sha256={Path(p).name:digest(p) for p in [__file__,g.__file__,student_lab.__file__,g.teacher_lab.__file__,
            g.runner.__file__,g.runner.legacy.__file__,__import__('run_size_augmentation').__file__]},
        selection='All fifteen predeclared candidates frozen before reserve predictions; no training, tuning or ranking-based selection.',
        limitation=manifest['rules'] + ['Raw-PPI novelty compares original unaugmented January inputs and February validation; augmented training copies are not included in that flag.'])
    report.mkdir(exist_ok=True)
    if (report/'plan.json').exists():
        assert read(report/'plan.json') == plan
    else:
        g.runner.atomic_json(report/'plan.json',plan)
    # Only now open the reserve for model evaluation; the complete candidate set is frozen.
    with np.load(data_path,allow_pickle=False) as archive:
        raw = dict(archive)
    novel = ~raw['seen_development_raw_ppi']
    assert len(raw['y']) == len(np.unique(raw['id'])) == 20000
    assert np.array_equal(np.bincount(raw['y']),[1000]*20) and np.char.startswith(raw['date'],'202502').all()
    assert novel.dtype == bool and novel.sum() == manifest['exact_raw_ppi_novel_rows']
    assert (np.bincount(raw['y'][novel],minlength=20)>0).all()
    g.runner.atomic_json(source/'evaluation_status.json',dict(status='evaluation_started',report=str(report),
        rule='Do not treat this reserve as untouched after this evaluation starts, even if the run fails.'))
    rows = []
    for item in selected:
        work,out = Path(item['work']),Path(item['run_dir'])
        with np.load(work/'validation.npz',allow_pickle=False) as archive:
            validation = dict(archive)
        with np.load(work/f'train_seed{item["seed"]}.npz',allow_pickle=False) as archive:
            assert not np.intersect1d(raw['id'],archive['id']).size
        assert not np.intersect1d(raw['id'],validation['id']).size
        model,config,record = g.load_run(work,out,'cuda')
        val_pred = g.scores(model,validation['X'],config,'cuda').argmax(1).numpy()
        assert g.runner.metrics(validation['y'],val_pred)['macro_f1'] == record['val']['macro_f1']
        metrics,predictions = {},dict(id=raw['id'],y=raw['y'],seen_development_raw_ppi=~novel)
        for variant in VARIANTS:
            pred = g.scores(model,raw['X'],config,'cuda',variant).argmax(1).numpy()
            metrics[variant] = dict(all=g.known_metrics(raw['y'],pred),
                raw_ppi_novel=g.known_metrics(raw['y'][novel],pred[novel]))
            predictions[variant] = pred.astype(np.int16)
        path = report/(item['label']+'_predictions.npz')
        np.savez_compressed(path,**predictions)
        rows.append(dict(candidate=item,metrics=metrics,predictions_sha256=digest(path)))
        assert digest(out/'best.pt') == item['sha256']
        g.runner.atomic_json(report/'progress.json',dict(status='running',completed=len(rows),rows=rows))
        print('RESERVED_EVALUATION_RESULT',json.dumps(dict(candidate=item['label'],
            all={v:metrics[v]['all']['natural']['macro_f1'] for v in VARIANTS},
            raw_ppi_novel={v:metrics[v]['raw_ppi_novel']['natural']['macro_f1'] for v in VARIANTS})),flush=True)
        del model
    assert len(rows) == 15
    grouped = {}
    for group in sorted({x['group'] for x in selected}):
        grouped[group] = {}
        for variant in VARIANTS:
            grouped[group][variant] = {}
            for subset in ['all','raw_ppi_novel']:
                values = [r['metrics'][variant][subset]['natural']['macro_f1'] for r in rows if r['candidate']['group'] == group]
                grouped[group][variant][subset] = dict(values=values,mean=statistics.mean(values),
                    sd=statistics.stdev(values) if len(values)>1 else None,seeds=len(values))
    g.runner.atomic_json(report/'summary.json',dict(status='stage_complete',plan=plan,rows=rows,grouped=grouped,
        reserve_rows=len(novel),raw_ppi_novel_rows=int(novel.sum()),scope='Same-month reserved source IDs; not external-site or future-month validation'))
    g.runner.atomic_json(report/'progress.json',dict(status='stage_complete',completed=15))
    g.runner.atomic_json(source/'evaluation_status.json',dict(status='observed',report=str(report),
        rule='These source IDs are no longer untouched data for subsequent adaptation.'))
    print('RESERVED_EVALUATION_COMPLETE',json.dumps(grouped),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',required=True,type=Path)
    main(parser.parse_args().root)
