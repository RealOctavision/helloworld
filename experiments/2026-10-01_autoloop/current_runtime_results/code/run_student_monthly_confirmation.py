"""Evaluate saved n5000 CE/KD students on three already-observed months."""
import argparse
import json
from pathlib import Path
import statistics
import numpy as np
import torch
import generalization_lab as g
import student_lab


def main(root):
    root = root.resolve(); work = root/'expanded'; report = root/'student_monthly_confirmation'
    read = lambda p: json.loads(p.read_text())
    digest = g.runner.legacy.digest
    confirmation = read(root/'student_scale_confirmation/summary.json')
    previous = read(root/'scaled_reference/summary.json')
    assert confirmation['status'] == previous['status'] == 'stage_complete'
    assert torch.cuda.is_available() and 'A100' in torch.cuda.get_device_name(0)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    manifest = read(work/'data_manifest.json')
    g.runner.legacy.CLASSES = manifest['classes']
    g.runner.legacy.CHECKPOINT = work/'30pktTCNET_256_CESNET_QUIC22_Week46_Domains.pth'
    sources = {m:root/f'evaluation/evaluation_{m}.npz' for m in ['202503','202504','202505']}
    for month,path in sources.items():
        assert digest(path) == previous['plan']['evaluation_sha256'][month]
    plan = dict(seeds=[42,43,44],months=list(sources),new_fits=0,new_month_evaluations=12,
        input_sha256={str(p.relative_to(root)):digest(p) for p in [*sources.values(),
            root/'student_scale_confirmation/summary.json',root/'scaled_reference/summary.json']},
        source_sha256={Path(p).name:digest(p) for p in [__file__,g.__file__,student_lab.__file__,
            g.teacher_lab.__file__,g.runner.__file__,g.runner.legacy.__file__]},
        selection='All fixed n5000 CE/KD pairs; no new selection or training',
        limitation='Previously observed March-May reference data; downstream subset/initialization seeds, not independent test datasets. Seed42 evaluations reused.')
    report.mkdir(exist_ok=True)
    if (report/'plan.json').exists():
        assert read(report/'plan.json') == plan
    else:
        g.runner.atomic_json(report/'plan.json',plan)
    rows = []
    for candidate in confirmation['rows']:
        config = candidate['config']; seed = config['seed']; model_type = config['model']
        out = Path(candidate['run_dir'])
        assert (out/'metrics.json').exists() and (out/'best.pt').exists(), 'Evaluation cannot create new fits'
        record = student_lab.train_one(work,config)  # Existing immutable-cache validation only.
        assert record['checkpoint_sha256'] == candidate['checkpoint_sha256']
        for key,module in [('student_lab',student_lab),('teacher_lab',g.teacher_lab),('runner',g.runner),('legacy',g.runner.legacy)]:
            assert record['source_hashes'][key] == digest(module.__file__)
        if seed != 42:
            model,loaded,_ = g.load_run(work,out,'cuda')
            with np.load(work/'validation.npz',allow_pickle=False) as a:
                baseline = g.runner.metrics(a['y'],g.scores(model,a['X'],loaded,'cuda').argmax(1).numpy())
            assert baseline['macro_f1'] == record['val']['macro_f1']
            del model
        for month,source in sources.items():
            if seed == 42:
                label = 'student_ce' if model_type == 'M3' else 'student_kd'
                old = next(r for r in previous['rows'] if r['candidate'] == label and r['month'] == month)
                assert old['checkpoint_sha256'] == record['checkpoint_sha256']
                prediction_path = root/'scaled_reference'/f'{label}_{month}_predictions.npz'
                assert digest(prediction_path) == old['predictions_sha256']
                metrics = old['metrics']
            else:
                result = g.evaluate(work,out,source,variants=['baseline'],save_predictions=True)['baseline']
                assert result['unknown_rows'] == 0
                metrics = result['metrics']
            row = dict(seed=seed,model=model_type,month=month,metrics=metrics,
                checkpoint_sha256=record['checkpoint_sha256'],reused=seed == 42,run_dir=str(out))
            rows.append(row)
            g.runner.atomic_json(report/'progress.json',dict(status='running',completed=len(rows),rows=rows))
            print('STUDENT_MONTHLY_RESULT',json.dumps(dict(seed=seed,model=model_type,month=month,
                f1=metrics['natural']['macro_f1'])),flush=True)
    assert len(rows) == len({(r['seed'],r['model'],r['month']) for r in rows}) == 18
    monthly = {}
    for month in sources:
        groups = {model:[next(r['metrics']['natural']['macro_f1'] for r in rows
            if (r['seed'],r['model'],r['month']) == (seed,model,month)) for seed in [42,43,44]] for model in ['M3','M5']}
        gains = [b-a for a,b in zip(groups['M3'],groups['M5'])]
        monthly[month] = dict(groups={k:dict(values=v,mean=statistics.mean(v),sd=statistics.stdev(v)) for k,v in groups.items()},
            paired_gain=dict(values=gains,mean=statistics.mean(gains),sd=statistics.stdev(gains),all_positive=all(x>0 for x in gains)))
    g.runner.atomic_json(report/'summary.json',dict(status='stage_complete',rows=rows,plan=plan,monthly=monthly))
    g.runner.atomic_json(report/'progress.json',dict(status='stage_complete',completed=18))
    print('STUDENT_MONTHLY_COMPLETE',json.dumps(monthly),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',required=True,type=Path)
    main(parser.parse_args().root)
