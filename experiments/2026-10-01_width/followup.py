"""Double student channels; reuse fixed January/February data and pretrained teachers.

python followup.py --base OLD_RESULTS --work NEW_RESULTS
March is a newly opened temporal test; April/May are already-seen references.
"""
import argparse
import csv
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
import zipfile

import numpy as np
import torch
from torch import nn
import runner

SEEDS = [42, 43, 44]
MONTHS = ['202503', '202504', '202505']
ORIGINAL_MODEL_FOR = runner.model_for


class WideStudent(runner.FeatureStudent):
    def __init__(self, classes):
        super().__init__(classes)
        self.blocks = nn.ModuleList([nn.Conv1d(3, 64, 5, padding=2),
                                    nn.Conv1d(64, 128, 3, padding=1),
                                    nn.Conv1d(128, 128, 3, padding=1)])
        self.head = nn.Linear(128, classes)


def model_for(config, pretrained=False):
    if config.get('width', 1) == 2 and config['model'] in ['M3', 'M5']:
        return WideStudent(len(runner.legacy.CLASSES))
    return ORIGINAL_MODEL_FOR(config, pretrained)


runner.model_for = model_for


def self_check():
    models = []
    for kind in ['M3', 'M5']:
        torch.manual_seed(42)
        models.append(model_for(dict(model=kind, width=2)))
    assert [layer.out_channels for layer in models[0].blocks] == [64, 128, 128]
    assert all(torch.equal(a, b) for a, b in zip(models[0].parameters(), models[1].parameters()))
    x = torch.zeros(2, 3, 30)
    x[:, :, :3] = torch.tensor([[0, 100, 200], [1, -1, 1], [1200, 90, 200]])
    scores = models[0](x)
    assert scores.shape == (2, len(runner.legacy.CLASSES)) and torch.isfinite(scores).all()
    runner.legacy.loss_fn(scores, torch.tensor([0, 1]), models[1](x).detach()).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in models[0].parameters())
    clone = model_for(dict(model='M5', width=2))
    clone.load_state_dict(models[0].state_dict(), strict=True)
    assert torch.equal(clone(x), scores)
    print('PASS: doubled channels, paired initialization, finite KD gradients, checkpoint reload', flush=True)


def benchmark(work, name):
    runner.legacy.CLASSES = json.loads((work / 'data_manifest.json').read_text())['classes']
    out = work / 'runs/seed42_n200' / name
    config = json.loads((out / 'config.json').read_text())
    torch.set_num_threads(1)
    model = model_for(config).eval()
    model.load_state_dict(torch.load(out / 'best.pt', weights_only=True, map_location='cpu'), strict=True)
    with np.load(work / 'validation.npz', allow_pickle=False) as data:
        x = torch.from_numpy(runner.clip(data['X'][:64]))
    with torch.inference_mode():
        for i in range(100):
            model(x[i % 64:i % 64 + 1])
        times = []
        for i in range(500):
            start = time.perf_counter_ns()
            model(x[i % 64:i % 64 + 1])
            times.append((time.perf_counter_ns() - start) / 1e6)
    record = dict(name=name, p50_ms=float(np.percentile(times, 50)),
                  p95_ms=float(np.percentile(times, 95)), batch=1, threads=1, precision='FP32',
                  parameters=sum(p.numel() for p in model.parameters()), platform=platform.platform(),
                  note='Fresh CPU process; internal encoding included; clipping and packet observation excluded.')
    runner.atomic_json(out / 'cpu_benchmark.json', record)
    print(json.dumps(record), flush=True)


def main(base, work):
    assert torch.cuda.is_available() and 'A100' in torch.cuda.get_device_name(0)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    work.mkdir(parents=True, exist_ok=True)
    data = json.loads((base / 'data_manifest.json').read_text())
    runner.legacy.CLASSES = data['classes']
    for name in ['data_manifest.json', 'validation.npz', *[f'train_seed{s}.npz' for s in SEEDS]]:
        target = work / name
        if not target.exists():
            shutil.copy2(base / name, target)
    for name, digest in data['artifacts'].items():
        assert runner.legacy.digest(work / name) == digest
    configs = []
    for seed in SEEDS:
        for name in ['M2', 'M3_lr0.003', 'M5_lr0.003']:
            source = base / 'runs' / f'seed{seed}_n200' / name
            config = json.loads((source / 'config.json').read_text())
            out = runner.output_dir(work, config)
            if not out.exists():
                shutil.copytree(source, out)
            assert runner.legacy.digest(out / 'best.pt') == json.loads((out / 'metrics.json').read_text())['checkpoint_sha256']
            configs.append(config)
    new_configs = [dict(name='W2_direct' if model == 'M3' else 'W2_KD', model=model, width=2,
                        seed=seed, budget=200, lr=.003, alpha=.5, tau=2., drop=None)
                   for model in ['M3', 'M5'] for seed in SEEDS]
    configs.extend(new_configs)
    runner.atomic_json(work / 'experiment_plan.json', dict(
        train_month='202501', validation_month='202502', new_test='202503',
        already_seen_references=['202504', '202505'], configs=configs,
        new_training_runs=6, reused_checkpoints=9, labels_per_class=200,
        seeds=SEEDS, features='first 30 packets: IPT, DIR, SIZE; same clipping and fixed encoding',
        lr=.003, alpha=.5, tau=2., max_epochs=120, patience=20, batch_size=128,
        selection='mean February macro-F1 over 3 seeds; ties prefer smaller model',
        scope='exploratory follow-up to April/May-informed hypothesis; March not used for selection',
        hardware=dict(gpu=torch.cuda.get_device_name(0), platform=platform.platform()),
        source_hashes={p.name: runner.legacy.digest(p) for p in [Path(__file__), Path(runner.__file__), Path(runner.legacy.__file__)]}))
    self_check()
    for config in new_configs:
        runner.log('FOLLOWUP_TRAIN', **config)
        runner.train_one(work, config)
    for seed in SEEDS:
        paired = [json.loads((work / 'runs' / f'seed{seed}_n200' / name / 'metrics.json').read_text())['initial_sha256']
                  for name in ['W2_direct', 'W2_KD']]
        assert paired[0] == paired[1]
    families = ['M3_lr0.003', 'M5_lr0.003', 'W2_direct', 'W2_KD']
    validation = {name: float(np.mean([json.loads((work / 'runs' / f'seed{s}_n200' / name / 'metrics.json').read_text())['val']['macro_f1'] for s in SEEDS])) for name in families}
    selected = max(families, key=lambda name: (validation[name], -families.index(name)))
    selected_width = max(['M3_lr0.003', 'W2_direct'], key=lambda name: validation[name])
    frozen = dict(selection_closed=True, selected_student=selected,
                  selected_width_by_direct_validation=selected_width, validation_means=validation,
                  configs=configs, checkpoints={str(runner.output_dir(work, c).relative_to(work)):
                  runner.legacy.digest(runner.output_dir(work, c) / 'best.pt') for c in configs})
    freeze_path = work / 'evaluation_freeze.json'
    if freeze_path.exists():
        assert json.loads(freeze_path.read_text()) == frozen
    else:
        runner.atomic_json(freeze_path, frozen)
    runner.log('SELECTION_FROZEN', **{k: frozen[k] for k in ['selected_student', 'validation_means']})
    development_ids = set()
    train_hashes = {}
    for path in [work / 'validation.npz', *[work / f'train_seed{s}.npz' for s in SEEDS]]:
        with np.load(path, allow_pickle=False) as a:
            development_ids.update(a['id'])
            if path.name.startswith('train'):
                seed = int(path.stem.removeprefix('train_seed'))
                indices = np.concatenate([np.flatnonzero(a['y'] == c)[:200] for c in range(len(data['classes']))])
                train_hashes[seed] = runner.split_hashes(a['X'][indices])
    for month in MONTHS:
        source = work / f'evaluation_{month}.npz' if month == '202503' else base / f'evaluation_{month}.npz'
        expected = json.loads((work / 'march_manifest.json').read_text())['sha256'] if month == '202503' else data['evaluation_artifacts'][source.name]
        assert runner.legacy.digest(source) == expected
        with np.load(source, allow_pickle=False) as a:
            raw = dict(a)
        assert not set(raw['id']) & development_ids
        assert np.char.startswith(raw['date'], month).all()
        y = np.asarray([data['codes'].index(int(code)) for code in raw['app']], dtype=np.int64)
        np.savez_compressed(work / f'evaluation_{month}_ids.npz', id=raw['id'], date=raw['date'], y=y)
        hashes = runner.split_hashes(raw['X'])
        x = torch.from_numpy(runner.clip(raw['X'])).cuda()
        runner.log('FOLLOWUP_EVALUATION', month=month, rows=len(y))
        for config in configs:
            out = runner.output_dir(work, config)
            result_path = out / f'test_{month}.json'
            pred_path = out / f'predictions_{month}.npz'
            if not (result_path.exists() and pred_path.exists()):
                model = model_for(config).cuda().eval()
                model.load_state_dict(torch.load(out / 'best.pt', weights_only=True, map_location='cpu'), strict=True)
                pred = runner.logits(model, x).argmax(1).numpy()
                result = runner.metrics(y, pred)
                unseen = ~np.isin(hashes, train_hashes[config['seed']])
                result.update(feature_unseen_rows=int(unseen.sum()), feature_unseen=runner.metrics(y[unseen], pred[unseen]))
                runner.atomic_json(result_path, result)
                np.savez_compressed(pred_path, pred=pred.astype(np.int16))
                del model
            with np.load(pred_path, allow_pickle=False) as a:
                actual = runner.metrics(y, a['pred'])
            saved = json.loads(result_path.read_text())
            assert actual['macro_f1'] == saved['macro_f1'] and actual['confusion_matrix'] == saved['confusion_matrix']
        del raw, x, hashes
    rows = []
    for config in configs:
        out = runner.output_dir(work, config)
        record = json.loads((out / 'metrics.json').read_text())
        row = dict(name=config['name'], seed=config['seed'], parameters=record['parameters'],
                   train_f1=record['train']['macro_f1'], val_f1=record['val']['macro_f1'])
        for month in MONTHS:
            row['f1_' + month] = json.loads((out / f'test_{month}.json').read_text())['macro_f1']
        rows.append(row)
    with (work / 'comparison.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    aggregates = []
    for name in ['M2', *families]:
        group = [r for r in rows if r['name'] == name]
        item = dict(name=name, parameters=group[0]['parameters'])
        for metric in ['val_f1', *['f1_' + month for month in MONTHS]]:
            values = [r[metric] for r in group]
            item[metric] = dict(mean=float(np.mean(values)), sd=float(np.std(values, ddof=1)), seeds=values)
        aggregates.append(item)
    runner.atomic_json(work / 'summary.json', dict(status='complete', selected_student=selected,
        aggregates=aggregates, new_training_runs=6, evaluated_checkpoints=15, monthly_evaluations=45))
    for name in ['M2', *families]:
        subprocess.run([sys.executable, __file__, '--benchmark', str(work), name], check=True)
    runner.atomic_json(work / 'verification.json', dict(status='passed', paired_initializations=3,
        verified_checkpoints=15, recomputed_monthly_predictions=45, cpu_benchmarks=5,
        source_ids_disjoint=True, march_selection_closed=True))
    archive = work.parent / 'QUIC_width_results_20261001.zip'
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as z:
        for p in sorted(work.rglob('*')):
            if p.is_file() and p.name not in ['evaluation_202503.npz']:
                z.write(p, 'results/' + str(p.relative_to(work)))
        for p in Path(__file__).parent.glob('*.py'):
            z.write(p, 'code/' + p.name)
    runner.log('FOLLOWUP_COMPLETE', archive=str(archive), bytes=archive.stat().st_size,
               sha256=runner.legacy.digest(archive), selected_student=selected, aggregates=aggregates)


if __name__ == '__main__':
    if '--check' in sys.argv:
        self_check()
    elif '--benchmark' in sys.argv:
        benchmark(Path(sys.argv[2]), sys.argv[3])
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument('--base', type=Path, required=True)
        parser.add_argument('--work', type=Path, required=True)
        args = parser.parse_args()
        main(args.base.resolve(), args.work.resolve())
