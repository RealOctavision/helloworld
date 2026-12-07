"""January supervised rejection on frozen seed42 neural features; no sweep."""
import argparse
import json
from pathlib import Path
import time
import warnings
import numpy as np
import torch
import sklearn
from scipy.special import expit
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import runner
import teacher_lab
import student_lab
import student_width4
import generalization_lab as g
from run_scaled_open_set import acceptance_by_app


def read_npz(path):
    with np.load(path, allow_pickle=False) as archive:
        return dict(archive)


@torch.inference_mode()
def features(model, raw, config):
    embeddings, predictions = [], []
    teacher = config['model'] in ['M1', 'M2', 'FrozenLinear']
    assert config.get('drop') is None
    for start in range(0, len(raw), 1024):
        x = runner.clip(g.perturb(raw[start:start+1024], 'baseline', np.random.default_rng(0)))
        x = torch.from_numpy(x).to('cuda')
        f = teacher_lab.extract_features(model, x) if teacher else model.forward_features(x)
        logits = model.backbone.forward_head(f) if teacher else model.head(f)
        assert torch.isfinite(f).all() and torch.isfinite(logits).all()
        embeddings.append(f.float().cpu().numpy())
        predictions.append(logits.argmax(1).cpu().numpy())
    return np.concatenate(embeddings), np.concatenate(predictions)


def fit_detector(x, y):
    x = np.asarray(x, dtype=np.float64)
    assert x.ndim == 2 and np.isfinite(x).all() and set(np.unique(y)) == {0, 1}
    scaler = StandardScaler().fit(x)
    model = LogisticRegression(C=1.0, solver='lbfgs', max_iter=1000, random_state=20261008)
    with warnings.catch_warnings(), threadpool_limits(limits=2):
        warnings.simplefilter('error', ConvergenceWarning)
        model.fit(scaler.transform(x), y)
    assert np.array_equal(model.classes_, [0, 1]) and int(model.n_iter_.max()) < 1000
    params = dict(mean=scaler.mean_, scale=scaler.scale_, coef=model.coef_[0], intercept=model.intercept_)
    assert all(np.isfinite(v).all() for v in params.values()) and (params['scale'] > 0).all()
    np.testing.assert_allclose(probability(x, params), model.predict_proba(scaler.transform(x))[:, 1], rtol=1e-12, atol=1e-12)
    return params, int(model.n_iter_.max())


def probability(x, params):
    # ponytail: fixed linear head; a nonlinear detector is only justified by this probe's results.
    x = np.asarray(x, dtype=np.float64)
    with threadpool_limits(limits=2):
        result = expit(((x-params['mean'])/params['scale']) @ params['coef'] + params['intercept'][0])
    assert result.shape == (len(x),) and np.isfinite(result).all()
    return result


def main(root):
    root = root.resolve(); out = root/'frozen_rejector'; out.mkdir(exist_ok=True)
    read = lambda p: json.loads(p.read_text())
    train_manifest = read(root/'rejector_data/data_manifest.json')
    train_path = root/'rejector_data/january_rejector_train.npz'
    val_path = root/'expanded/validation.npz'
    test_path = root/'evaluation/open_set_202503.npz'
    hashes = dict(train=runner.legacy.digest(train_path), validation=runner.legacy.digest(val_path), test=runner.legacy.digest(test_path))
    assert hashes == dict(train='34afcb804469b51fff4a37eb0ccc7db31cea218873b6ad4eb3223e89aca74e37',
        validation='4b271a7d9f62b0439094f1a1fd889bf37d0aef93a735054fd7a24b31f1c2e844',
        test='69029b5d76ae117997e84a22fd20763802be5f7bd5f30421d301f8cc09545203')
    assert train_manifest['npz_sha256'] == hashes['train']
    baseline = read(root/'scaled_open_set/summary.json'); assert baseline['status'] == 'stage_complete'
    labels = ['teacher_mix25', 'student_width2_kd_mix25', 'student_width4_kd_mix25']
    selected = [next(row for row in baseline['rows'] if row['candidate']['label'] == label) for label in labels]
    plan = dict(candidates=[r['candidate'] for r in selected], data_sha256=hashes,
        detector=dict(model='StandardScaler + LogisticRegression', C=1., solver='lbfgs', max_iter=1000, seed=20261008),
        calibration='Original February known validation; 10th quantile(method=lower); accept probability>=threshold',
        selection='Three candidates fixed before detector fitting; no threshold/hyperparameter selection on March',
        source_sha256={Path(p).name:runner.legacy.digest(p) for p in [__file__, runner.__file__, runner.legacy.__file__,
            teacher_lab.__file__, student_lab.__file__, student_width4.__file__, g.__file__, Path(__file__).with_name('run_scaled_open_set.py')]},
        versions=dict(torch=torch.__version__, sklearn=sklearn.__version__, numpy=np.__version__),
        limitations=train_manifest['interpretation']+['March was already observed; artificial 50/50 pool, not independent test or deployment prevalence.',
            'All33 outside-head app categories are represented in January rejection training; not unseen-class evaluation.'])
    if (out/'plan.json').exists():
        assert read(out/'plan.json') == plan, 'Existing frozen plan differs'
    else:
        runner.atomic_json(out/'plan.json', plan)
    train, val, test = map(read_npz, [train_path, val_path, test_path])
    assert len(train['y']) == 20000 and (train['y'] >= 0).sum() == 10000
    assert np.char.startswith(train['date'], '202501').all()
    assert not np.intersect1d(train['id'], val['id']).size and not np.intersect1d(train['id'], test['id']).size
    assert train_manifest['classes'] == read(root/'expanded/data_manifest.json')['classes']
    assert torch.cuda.is_available() and 'A100' in torch.cuda.get_device_name(0)
    torch.set_num_threads(2); torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    rows = []
    with student_width4.enabled():
        for previous in selected:
            candidate = previous['candidate']; label = candidate['label']; directory = out/label; directory.mkdir(exist_ok=True)
            runner.atomic_json(out/'progress.json', dict(status='running', current=label, completed=len(rows)))
            started = time.monotonic()
            model, config, record = g.load_run(candidate['work'], candidate['run_dir'], 'cuda')
            model.requires_grad_(False)
            assert record['checkpoint_sha256'] == candidate['checkpoint_sha256']
            tx, _ = features(model, train['X'], config)
            params, iterations = fit_detector(tx, (train['y'] >= 0).astype(np.int64)); del tx
            np.savez_compressed(directory/'detector.npz', **params)
            params = read_npz(directory/'detector.npz')
            vx, vp = features(model, val['X'], config)
            assert abs(runner.metrics(val['y'], vp)['macro_f1'] - record['val']['macro_f1']) < 1e-12
            validation_probability = probability(vx, params); del vx
            threshold = float(np.quantile(validation_probability, .1, method='lower'))
            calibration = dict(threshold=threshold, known_coverage=float((validation_probability >= threshold).mean()), rows=len(vp))
            ex, pred = features(model, test['X'], config)
            confidence = probability(ex, params); del ex
            saved_path = Path(candidate['run_dir'])/'generalization/open_set_202503/baseline_predictions.npz'
            assert runner.legacy.digest(saved_path) == previous['results']['baseline']['predictions_sha256']
            saved = read_npz(saved_path)
            assert all(np.array_equal(saved[k], test[k]) for k in ['id', 'y']) and np.array_equal(saved['pred'], pred)
            operating = g.rejection_curve(test['y'], pred, confidence, [threshold])[0]
            breakdown = acceptance_by_app(test['app'], test['y'], confidence, threshold, train_manifest['app_names'])
            np.savez_compressed(directory/'predictions.npz', id=test['id'], y=test['y'], app=test['app'], pred=pred,
                known_probability=confidence, accepted=confidence>=threshold)
            np.savez_compressed(directory/'calibration_predictions.npz', id=val['id'], y=val['y'], pred=vp, known_probability=validation_probability)
            assert runner.legacy.digest(Path(candidate['run_dir'])/'best.pt') == candidate['checkpoint_sha256']
            row = dict(candidate=candidate, calibration=calibration, operating=operating, breakdown=breakdown,
                feature_dimension=len(params['coef']), iterations=iterations, elapsed_seconds=time.monotonic()-started,
                baseline=dict(operating=previous['operating'], breakdown=previous['breakdown']),
                known_f1=previous['results']['baseline']['metrics']['natural']['macro_f1'],
                artifacts={p.name:runner.legacy.digest(p) for p in directory.glob('*.npz')})
            runner.atomic_json(directory/'result.json', row); rows.append(row)
            runner.atomic_json(out/'summary.json', dict(status='running', plan=plan, rows=rows))
            print('FROZEN_REJECTOR_RESULT', json.dumps(dict(candidate=label, calibration=calibration, operating=operating,
                named_unknown_accept=breakdown['named_unknown_apps']['accept_rate'], background_accept=breakdown['background']['accept_rate'],
                baseline_operating=previous['operating'], elapsed_seconds=row['elapsed_seconds'])), flush=True)
            del model; torch.cuda.empty_cache()
    runner.atomic_json(out/'summary.json', dict(status='stage_complete', plan=plan, rows=rows))
    runner.atomic_json(out/'progress.json', dict(status='stage_complete', completed=len(rows)))
    print('FROZEN_REJECTOR_COMPLETE', len(rows), flush=True)


def self_check():
    import tempfile
    rng = np.random.default_rng(3); x = rng.normal(size=(200, 5)); x[:, 4] = 7
    y = (x[:, 0] + x[:, 1] > 0).astype(np.int64)
    params, _ = fit_detector(x, y)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder)/'detector.npz'; np.savez_compressed(path, **params)
        p = probability(x, read_npz(path)); np.testing.assert_array_equal(p, probability(x, params))
    assert ((p >= .5) == y).mean() > .95
    threshold = np.quantile(p[y == 1], .1, method='lower')
    assert (p[y == 1] >= threshold).mean() >= .9
    from run_scaled_open_set import self_check as group_check
    group_check()
    print('PASS: logistic export/reload, constant features, known-label direction, validation retention')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path); parser.add_argument('--self-check', action='store_true')
    args = parser.parse_args()
    if args.self_check:
        self_check()
    elif args.root:
        main(args.root)
    else:
        parser.error('--root required')
