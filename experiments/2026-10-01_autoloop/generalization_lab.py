"""Reference evaluation and deployment measurements for explicitly supplied runs.

March/April/May have already been observed. This module never selects a model
from these results. Temperature and the 90% retention threshold use validation.
"""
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
import teacher_lab

VARIANTS = ['baseline', 'prefix10', 'prefix20', 'prefix30', 'timing0.5',
            'timing2', 'timing_jitter20', 'size0.95', 'size1.05', 'loss10']
THRESHOLDS = [0., .5, .7, .8, .9, .95, .99]


def resolve(work, path):
    path = Path(path)
    return path if path.is_absolute() else Path(work) / path


def load_run(work, run_dir, device='cpu'):
    work, run_dir = Path(work), resolve(work, run_dir)
    runner.legacy.CLASSES = json.loads((work / 'data_manifest.json').read_text())['classes']
    config = json.loads((run_dir / 'config.json').read_text())
    record = json.loads((run_dir / 'metrics.json').read_text())
    checkpoint = run_dir / 'best.pt'
    if (record.get('status') != 'complete' or record.get('config') != config
            or runner.legacy.digest(checkpoint) != record['checkpoint_sha256']):
        raise ValueError(f'Incomplete or changed checkpoint: {run_dir}')
    if config['model'] in ['M1', 'M2', 'FrozenLinear']:
        # The complete downstream checkpoint includes the encoder already.
        options = dict(config)
        options.pop('encoder_path', None)
        if options['model'] == 'FrozenLinear':
            options.update(model='M2', freeze='head')
        model = teacher_lab.make_model(options)
    else:
        import student_lab
        options = dict(config)
        options.setdefault('architecture', 'width2' if config.get('width') == 2 else 'small')
        model = student_lab.make_model(options)
    model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location='cpu'), strict=True)
    return model.to(device).eval(), config, record


def perturb(ppi, variant, rng):
    """Apply stress before clipping. Padding is kept zero; packet loss is compacted."""
    x = np.array(ppi, dtype=np.float32, copy=True)
    if x.ndim != 3 or x.shape[1:] != (3, 30) or not np.isfinite(x).all():
        raise ValueError('Expected finite raw PPI (N,3,30)')
    valid = x[:, 1] != 0
    if not np.isin(x[:, 1], [-1, 0, 1]).all():
        raise ValueError('DIR must be -1, 0, or 1')
    if variant.startswith('prefix'):
        packets = int(variant.removeprefix('prefix'))
        if packets not in [10, 20, 30]:
            raise ValueError('Prefix must contain 10, 20, or 30 packets')
        x[:, :, packets:] = 0
    elif variant in ['timing0.5', 'timing2']:
        x[:, 0] *= float(variant.removeprefix('timing'))
    elif variant == 'timing_jitter20':
        x[:, 0] *= rng.uniform(.8, 1.2, valid.shape)
    elif variant in ['size0.95', 'size1.05']:
        x[:, 2] = np.rint(x[:, 2] * float(variant.removeprefix('size')))
    elif variant == 'loss10':
        removed = (rng.random(valid.shape) < .1) & valid
        removed[:, 0] = False  # Retain the first observation and its time origin.
        for row in range(len(x)):
            positions = np.flatnonzero(valid[row])
            kept = positions[~removed[row, positions]]
            elapsed = np.cumsum(x[row, 0, positions], dtype=np.float64)
            observed_times = elapsed[~removed[row, positions]]
            compact = x[row][:, kept].copy()
            compact[0] = np.diff(observed_times, prepend=0)
            x[row] = 0
            x[row, :, :len(kept)] = compact
    elif variant != 'baseline':
        raise ValueError(f'Unknown stress condition: {variant}')
    x *= (x[:, 1:2] != 0)
    return x


@torch.inference_mode()
def scores(model, raw, config, device, variant='baseline', seed=20261001, batch=1024):
    rng = np.random.default_rng(seed)
    outputs = []
    for start in range(0, len(raw), batch):
        x = runner.clip(perturb(raw[start:start + batch], variant, rng))
        if config['model'] in ['M1', 'M2', 'FrozenLinear'] and config.get('drop') is not None:
            x[:, config['drop']] = 0  # Match teacher training channel ablations.
        outputs.append(model(torch.from_numpy(x).to(device)).float().cpu())
    if not outputs:
        raise ValueError('Evaluation data is empty')
    result = torch.cat(outputs)
    if not torch.isfinite(result).all():
        raise ValueError('Nonfinite prediction logits')
    return result


def temperature_fit(logits, labels):
    """Fit one positive scalar to validation cross entropy with bounded search."""
    known = np.asarray(labels) >= 0
    x = logits.numpy()[known].astype(np.float64)
    y = np.asarray(labels)[known]
    if len(y) == 0:
        raise ValueError('Validation has no known labels')
    def objective(log_t):
        scaled = x / np.exp(log_t)
        maximum = scaled.max(axis=1)
        return float(np.mean(maximum + np.log(np.exp(scaled - maximum[:, None]).sum(1))
                             - scaled[np.arange(len(y)), y]))
    grid = np.linspace(np.log(.05), np.log(20.), 61)
    index = int(np.argmin([objective(point) for point in grid]))
    left, right = grid[max(0, index - 1)], grid[min(len(grid) - 1, index + 1)]
    for _ in range(30):
        a, b = left + (right - left) / 3, right - (right - left) / 3
        if objective(a) <= objective(b):
            right = b
        else:
            left = a
    temperature = float(np.exp((left + right) / 2))
    return temperature, dict(before_nll=objective(0.), after_nll=objective(np.log(temperature)),
                             bounds=[.05, 20.], fit_split='validation only')


def confidence(logits, temperature=1.):
    return (logits / temperature).softmax(1).max(1).values.numpy()


def ece(labels, predictions, confidences, bins=15):
    labels, predictions, confidences = map(np.asarray, [labels, predictions, confidences])
    known = labels >= 0
    labels, predictions, confidences = labels[known], predictions[known], confidences[known]
    if not len(labels):
        return None
    memberships = np.minimum((confidences * bins).astype(int), bins - 1)
    return float(sum(np.mean(memberships == b) * abs(np.mean(predictions[memberships == b] == labels[memberships == b])
                      - np.mean(confidences[memberships == b])) for b in range(bins) if np.any(memberships == b)))


def known_metrics(labels, predictions):
    known = np.asarray(labels) >= 0
    if not known.any():
        return None
    natural = runner.metrics(np.asarray(labels)[known], np.asarray(predictions)[known])
    matrix = np.asarray(natural['confusion_matrix'], dtype=np.float64)
    counts = matrix.sum(1)
    balanced = np.divide(matrix, counts[:, None], out=np.zeros_like(matrix), where=counts[:, None] > 0)
    tp = np.diag(balanced)
    precision = np.divide(tp, balanced.sum(0), out=np.zeros_like(tp), where=balanced.sum(0) > 0)
    recall = tp
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros_like(tp), where=precision + recall > 0)
    return dict(natural=natural, balanced=dict(accuracy=float(tp.sum() / max(1, np.count_nonzero(counts))),
                macro_f1=float(f1.mean()), precision=precision.tolist(), recall=recall.tolist(), f1=f1.tolist(),
                supported_classes=int(np.count_nonzero(counts)),
                note='Same observations, equal total weight for each represented class; no resampling'))


def rejection_curve(labels, predictions, confidences, thresholds=THRESHOLDS):
    labels, predictions, confidences = map(np.asarray, [labels, predictions, confidences])
    known, unknown = labels >= 0, labels < 0
    rows = []
    for threshold in thresholds:
        accepted = confidences >= threshold
        retained = accepted & known
        rows.append(dict(threshold=float(threshold), coverage=float(accepted.mean()), accepted=int(accepted.sum()),
                    known_coverage=float(accepted[known].mean()) if known.any() else None,
                    unknown_false_accept=float(accepted[unknown].mean()) if unknown.any() else None,
                    accepted_known_accuracy=float((labels[retained] == predictions[retained]).mean()) if retained.any() else None))
    return rows


def labels_for(raw, manifest):
    if 'y' in raw:
        labels = np.asarray(raw['y'])
        if not np.issubdtype(labels.dtype, np.integer):
            raise ValueError('Labels must contain integers')
        labels = labels.astype(np.int64)
    else:
        mapping = {code: index for index, code in enumerate(manifest['codes'])}
        labels = np.asarray([mapping.get(int(code), -1) for code in raw['app']], dtype=np.int64)
    if labels.shape != (len(raw['X']),) or ((labels < -1) | (labels >= len(manifest['classes']))).any():
        raise ValueError('Labels must be -1 (unknown) or a class index')
    return labels


def evaluate(work, run_dir, evaluation_path, device='cuda', variants=VARIANTS, seed=20261001,
             batch=1024, save_predictions=True):
    work, run_dir, source = Path(work), resolve(work, run_dir), resolve(work, evaluation_path)
    if any(variant not in VARIANTS for variant in variants) or batch < 1:
        raise ValueError('Invalid evaluation variants or batch size')
    model, config, record = load_run(work, run_dir, device)
    manifest = json.loads((work / 'data_manifest.json').read_text())
    val_path = work / 'validation.npz'
    for path in [source, val_path]:
        expected = {**manifest.get('artifacts', {}), **manifest.get('evaluation_artifacts', {})}.get(path.name)
        if expected and runner.legacy.digest(path) != expected:
            raise ValueError(f'Prepared source changed: {path}')
    out = run_dir / 'generalization' / source.stem
    out.mkdir(parents=True, exist_ok=True)
    plan = dict(config=config, checkpoint_sha256=record['checkpoint_sha256'],
                evaluation_path=str(source), evaluation_sha256=runner.legacy.digest(source),
                validation_sha256=runner.legacy.digest(val_path), script_sha256=runner.legacy.digest(__file__),
                source_hashes={name: runner.legacy.digest(path) for name, path in
                               [('runner', runner.__file__), ('legacy', runner.legacy.__file__),
                                ('model', sys.modules[type(model).__module__].__file__),
                                ('data_manifest', work / 'data_manifest.json')]},
                variants=list(variants), perturbation_seed=seed, batch=batch, device=str(device),
                save_predictions=save_predictions, torch_version=torch.__version__,
                selection='Supplied checkpoint; no model/hyperparameter selection using reference results',
                status='already-observed reference / exploratory stress evaluation',
                timing_note='Multipliers/jitter are synthetic stress, not measurements of a deployment network')
    plan_path = out / 'plan.json'
    if plan_path.exists() and json.loads(plan_path.read_text()) != plan:
        raise ValueError(f'Evaluation identity changed: {out}')
    runner.atomic_json(plan_path, plan)
    with np.load(val_path, allow_pickle=False) as archive:
        val = dict(archive)
    val_y = labels_for(val, manifest)
    val_scores = scores(model, val['X'], config, device, batch=batch)
    temperature, calibration = temperature_fit(val_scores, val_y)
    val_pred = val_scores.argmax(1).numpy()
    val_confidence = confidence(val_scores, temperature)
    threshold = float(np.quantile(val_confidence[val_y >= 0], .1, method='lower'))
    calibration.update(temperature=temperature, ece_before=ece(val_y, val_pred, confidence(val_scores)),
                       ece_after=ece(val_y, val_pred, val_confidence), rejection_threshold=threshold,
                       target_known_coverage=.9, note='Calibration fit and diagnostics share validation; ECE is in-sample')
    runner.atomic_json(out / 'calibration.json', calibration)
    with np.load(source, allow_pickle=False) as archive:
        raw = dict(archive)
    y = labels_for(raw, manifest)
    if 'id' in raw:
        if len(np.unique(raw['id'])) != len(y):
            raise ValueError('Repeated evaluation source IDs')
        development_ids = set(val['id'].tolist())
        train_path = work / f"train_seed{config['seed']}.npz"
        with np.load(train_path, allow_pickle=False) as archive:
            development_ids.update(archive['id'].tolist())
        if set(raw['id'].tolist()) & development_ids:
            raise ValueError('Evaluation source IDs overlap training/validation')
    results = {}
    for variant in variants:
        result_path = out / f'{variant}.json'
        prediction_path = out / f'{variant}_predictions.npz'
        if result_path.exists():
            cached = json.loads(result_path.read_text())
            if save_predictions and (not prediction_path.exists() or
                    runner.legacy.digest(prediction_path) != cached.get('predictions_sha256')):
                raise ValueError(f'Completed predictions changed: {prediction_path}')
            results[variant] = cached
            continue
        logits = scores(model, raw['X'], config, device, variant, seed, batch)
        pred = logits.argmax(1).numpy()
        calibrated_confidence = confidence(logits, temperature)
        result = dict(condition=variant, known_rows=int((y >= 0).sum()), unknown_rows=int((y < 0).sum()),
                      metrics=known_metrics(y, pred), ece_before=ece(y, pred, confidence(logits)),
                      ece_after=ece(y, pred, calibrated_confidence),
                      rejection=rejection_curve(y, pred, calibrated_confidence, [*THRESHOLDS, threshold]))
        if save_predictions:
            np.savez_compressed(prediction_path, y=y, pred=pred.astype(np.int16),
                                confidence=calibrated_confidence, **({'id': raw['id']} if 'id' in raw else {}))
            result['predictions_sha256'] = runner.legacy.digest(prediction_path)
        runner.atomic_json(result_path, result)
        results[variant] = result
        runner.log('REFERENCE_EVALUATION', name=config['name'], source=source.name, condition=variant,
                   macro_f1=None if result['metrics'] is None else result['metrics']['natural']['macro_f1'])
    runner.atomic_json(out / 'summary.json', dict(plan=plan, calibration=calibration, results=results))
    return results


def benchmark_cpu(work, run_dir, samples=500, warmups=100):
    """Call through --benchmark in a fresh process, as benchmark_fresh does."""
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    model, config, record = load_run(work, run_dir)
    with np.load(Path(work) / 'validation.npz', allow_pickle=False) as archive:
        raw = archive['X'][:64]
    inference, preprocessing = [], []
    with torch.inference_mode():
        for index in range(warmups + samples):
            row = index % len(raw)
            start = time.perf_counter_ns()
            one = torch.from_numpy(runner.clip(raw[row:row + 1]))
            if config['model'] in ['M1', 'M2', 'FrozenLinear'] and config.get('drop') is not None:
                one[:, config['drop']] = 0
            prep_ms = (time.perf_counter_ns() - start) / 1e6
            start = time.perf_counter_ns()
            model(one)
            infer_ms = (time.perf_counter_ns() - start) / 1e6
            if index >= warmups:
                preprocessing.append(prep_ms)
                inference.append(infer_ms)
    percentiles = lambda values: dict(p50_ms=float(np.percentile(values, 50)), p95_ms=float(np.percentile(values, 95)))
    result = dict(name=config['name'], checkpoint_sha256=record['checkpoint_sha256'], batch=1, threads=1,
                  precision='FP32', warmups=warmups, samples=samples,
                  preprocessing=percentiles(preprocessing), inference=percentiles(inference),
                  total=percentiles(np.asarray(preprocessing) + inference),
                  parameters=sum(p.numel() for p in model.parameters()),
                  inference_parameters=record.get('inference_parameters', sum(p.numel() for p in model.parameters())),
                  peak_process_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss /
                                       (1024**2 if sys.platform == 'darwin' else 1024),
                  platform=platform.platform(), torch_version=torch.__version__,
                  note='Fresh CPU process; inference includes internal encodings; excludes packet acquisition, '
                       'flow assembly and external application overhead. RSS includes imports/model loading.')
    runner.atomic_json(resolve(work, run_dir) / 'cpu_benchmark.json', result)
    print(json.dumps(result), flush=True)
    return result


def benchmark_fresh(work, run_dir):
    subprocess.run([sys.executable, __file__, '--benchmark', '--work', str(work), '--run', str(run_dir)],
                   check=True, env=dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1'))
    return json.loads((resolve(work, run_dir) / 'cpu_benchmark.json').read_text())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--run', type=Path, action='append', required=True)
    parser.add_argument('--evaluation', type=Path, action='append')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--benchmark', action='store_true')
    parser.add_argument('--variants', nargs='+', choices=VARIANTS, default=VARIANTS)
    args = parser.parse_args()
    if args.benchmark:
        if len(args.run) != 1:
            parser.error('--benchmark accepts one run in a fresh process')
        benchmark_cpu(args.work, args.run[0])
    else:
        if not args.evaluation:
            parser.error('--evaluation is required unless benchmarking')
        torch.set_num_threads(2)
        for run_dir in args.run:
            for source in args.evaluation:
                evaluate(args.work, run_dir, source, args.device, args.variants)
