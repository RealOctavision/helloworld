"""First bounded development comparison: prefix statistics with/without IPT."""
import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = HERE.parent / '2026-10-30_midterm_restart'
sys.path.insert(0, str(BASE))
from data import canonical, digest, save_npz, write_json
from models import statistics
from training import metrics, selection_key


def main():
    out = HERE / 'statistics_development'
    if out.exists():
        raise FileExistsError('Preserve existing comparison results')
    prepared = HERE / 'prepared'
    expanded = prepared / 'label_budgets'
    split = json.loads((prepared / 'manifest.json').read_text())
    budget = json.loads((expanded / 'manifest.json').read_text())
    if digest(prepared / 'manifest.json') != budget['source_split_manifest_sha256']:
        raise ValueError('Split differs from expanded labels')
    ppi = np.load(ROOT / split['cache'] / 'ppi.npy', mmap_mode='r')
    if digest(prepared / 'validation.npz') != split['artifacts']['validation.npz']:
        raise ValueError('Validation artifact changed')
    with np.load(prepared / 'validation.npz', allow_pickle=False) as z:
        validation = dict(z)
    vx, names = statistics(canonical(ppi[validation['cache_row']].transpose(0, 2, 1)))
    assert names[:10] == ['packet_count','forward_count','reverse_count','direction_changes',
                          'size_mean','size_std','size_min','size_max','size_sum','size_median']
    probe = canonical(ppi[validation['cache_row'][:128]].transpose(0, 2, 1))
    changed = probe.copy()
    changed[:, 0] = np.where(changed[:, 1] != 0, 65000, 0)
    original_features, _ = statistics(probe)
    changed_features, _ = statistics(changed)
    assert np.array_equal(original_features[:, :10], changed_features[:, :10])
    assert not np.array_equal(original_features[:, 10:], changed_features[:, 10:])
    settings = dict(objective='multiclass', num_class=20, metric='None', learning_rate=.05,
                    num_leaves=31, min_data_in_leaf=20, lambda_l2=1., num_threads=1,
                    deterministic=True, force_col_wise=True, verbosity=-1)
    out.mkdir()
    write_json(out / 'protocol.json', {
        'purpose': 'Development comparison of non-temporal 10 vs all 16 first30 statistics',
        'seeds': [701, 702], 'train_per_class': 2000, 'validation_per_class': 200,
        'max_rounds': 500, 'early_stopping_patience': 30,
        'selection': 'validation Macro-F1, then lower CE, then earlier iteration',
        'settings': settings, 'features': {'no_ipt': names[:10], 'with_ipt': names},
        'test_scores': 'Not calculated; no test inputs loaded',
        'timing_invariance_check': True, 'label_manifest_sha256': digest(expanded / 'manifest.json'),
        'code_hashes': {'runner': digest(Path(__file__)), 'models': digest(BASE / 'models.py'),
                        'training': digest(BASE / 'training.py')},
    })
    results = []
    for seed in (701, 702):
        path = expanded / f'train_s{seed}.npz'
        if digest(path) != budget['artifacts'][path.name]['sha256']:
            raise ValueError('Training samples changed')
        with np.load(path, allow_pickle=False) as z:
            train = dict(z)
        assert np.bincount(train['y'], minlength=20).tolist() == [2000] * 20
        assert not np.intersect1d(train['id'], validation['id']).size
        x, _ = statistics(canonical(ppi[train['cache_row']].transpose(0, 2, 1)))
        for arm, width in [('no_ipt', 10), ('with_ipt', 16)]:
            folder = out / f'{arm}_s{seed}'
            folder.mkdir()
            history, best = [], {'key': None, 'iteration': None}
            def evaluate(predictions, dataset):
                score = metrics(validation['y'], predictions, 20)
                step = len(history) + 1
                history.append({'iteration': step, 'macro_f1': score['macro_f1'],
                                'ce': score['gt_cross_entropy']})
                key = selection_key(score, step)
                if best['key'] is None or key > best['key']:
                    best.update(key=key, iteration=step)
                return [('macro_f1', score['macro_f1'], True)]
            t = time.perf_counter()
            print(f'START {arm} seed={seed} train=40000 validation=4000', flush=True)
            trainset = lgb.Dataset(x[:, :width], label=train['y'], feature_name=names[:width])
            valset = lgb.Dataset(vx[:, :width], label=validation['y'], reference=trainset)
            model = lgb.train(dict(settings, seed=seed), trainset, num_boost_round=500,
                              valid_sets=[valset], feval=evaluate, keep_training_booster=True,
                              callbacks=[lgb.early_stopping(30, first_metric_only=True, verbose=False)])
            model.save_model(str(folder / 'best.txt'), num_iteration=best['iteration'])
            restored = lgb.Booster(model_file=str(folder / 'best.txt'))
            probabilities = restored.predict(vx[:, :width], num_threads=1)
            assert np.array_equal(probabilities, model.predict(vx[:, :width],
                                  num_iteration=best['iteration'], num_threads=1))
            score = metrics(validation['y'], probabilities, 20)
            result = {'seed': seed, 'arm': arm, 'features': names[:width],
                      'selected_iteration': best['iteration'], 'completed_iterations': len(history),
                      'elapsed_seconds': time.perf_counter() - t, 'validation': score,
                      'train_artifact_sha256': digest(path),
                      'model_sha256': digest(folder / 'best.txt')}
            write_json(folder / 'metrics.json', result)
            write_json(folder / 'history.json', history)
            save_npz(folder / 'validation_predictions.npz', id=validation['id'],
                     y=validation['y'], probabilities=probabilities)
            results.append(result)
            write_json(out / 'results.json', {'status': 'complete' if len(results)==4 else 'running',
                       'test_scored': False, 'results': results})
            print(json.dumps({'seed': seed, 'arm': arm, 'validation_f1': score['macro_f1'],
                              'best_iteration': best['iteration'], 'seconds': result['elapsed_seconds']}), flush=True)


if __name__ == '__main__':
    main()
