"""E1: frozen-model logits and preregistered one-dimensional prior correction.

No backbone training. Model/selection/data contracts are hashed before evaluation.
Original artifacts are read-only. Run with the existing project Python environment.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp
from sklearn.metrics import f1_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / 'calibration'
Q1 = ROOT / 'experiments/2026-11-02_q1_teacher_kd'
REPORT = ROOT / 'reports/2026-11-05_autonomous_research/calibration.md'
sys.path.insert(0, str(Q1))
from models import make_model


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def dump(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def csv_write(path, rows):
    if not rows:
        return
    with Path(path).open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


def utc():
    return datetime.now(timezone.utc).isoformat()


def source_path(value):
    p = Path(value)
    return p if p.is_absolute() else ROOT / p


def configure():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.backends.nnpack.set_flags(False)


def protocol():
    p = read(OUT / 'protocol.json')
    for j in p['jobs']:
        if sha(source_path(j['checkpoint_path'])) != j['checkpoint_sha256']:
            raise ValueError('Frozen checkpoint changed: ' + j['id'])
    return p


def contract():
    d = read(OUT / 'data_contract.json')
    if d['protocol_sha256'] != sha(OUT / 'protocol.json'):
        raise ValueError('Protocol changed after data binding')
    for v in d['sources'].values():
        if sha(source_path(v['path'])) != v['sha256']:
            raise ValueError('Bound data changed: ' + v['path'])
    return d


def metric_cm(cm):
    cm = np.asarray(cm, dtype=np.float64)
    support, predicted = cm.sum(1), cm.sum(0)
    tp = np.diag(cm)
    den = support + predicted
    f1 = np.divide(2 * tp, den, out=np.zeros_like(tp), where=den > 0)
    precision = np.divide(tp, predicted, out=np.zeros_like(tp), where=predicted > 0)
    recall = np.divide(tp, support, out=np.zeros_like(tp), where=support > 0)
    eq = np.divide(cm, support[:, None], out=np.zeros_like(cm), where=support[:, None] > 0)
    eqden = eq.sum(0) + eq.sum(1)
    eqf1 = np.divide(2 * np.diag(eq), eqden, out=np.zeros_like(tp), where=eqden > 0)
    return {'n': int(cm.sum()), 'natural_macro_f1': float(f1.mean()),
            'uniform_macro_f1': float(eqf1.mean()), 'accuracy': float(tp.sum() / cm.sum()),
            'balanced_accuracy': float(recall.mean()), 'support': support.astype(int).tolist(),
            'precision': precision.tolist(), 'recall': recall.tolist(),
            'per_class_f1': f1.tolist(), 'confusion': cm.astype(int).tolist()}


def score(y, logits):
    y = np.asarray(y, dtype=np.int64)
    z = np.asarray(logits, dtype=np.float64)
    c = z.shape[1]
    if z.shape[0] != len(y) or not np.isfinite(z).all():
        raise ValueError('Invalid logits')
    pred = z.argmax(1)
    cm = np.bincount(y * c + pred, minlength=c*c).reshape(c, c)
    m = metric_cm(cm)
    lp = z - logsumexp(z, axis=1, keepdims=True)
    probability = np.exp(lp)
    m['nll'] = float(-lp[np.arange(len(y)), y].mean())
    m['brier'] = float((np.square(probability).sum(1) - 2 * probability[np.arange(len(y)), y] + 1).mean())
    confidence = probability.max(1)
    bins = np.minimum((confidence * 15).astype(int), 14)
    m['ece15'] = sum(float((bins == k).mean()) * abs(float(confidence[bins == k].mean()) -
                    float((pred[bins == k] == y[bins == k]).mean())) for k in range(15) if np.any(bins == k))
    # Independently weighted confusion/F1 route: equal per-class mass.
    n = np.bincount(y, minlength=c)
    w = 1. / n[y]
    alternate = f1_score(y, pred, labels=np.arange(c), average='macro', sample_weight=w, zero_division=0)
    if not np.isclose(m['uniform_macro_f1'], alternate, atol=1e-12, rtol=0):
        raise ValueError('Uniform weighted-confusion consistency failure')
    return m


@torch.inference_mode()
def cached_logits(job, name, input_path):
    input_path = source_path(input_path)
    folder = OUT / 'logits' / job['id']
    target, meta_path = folder / f'{name}.npz', folder / f'{name}.json'
    identity = {'job': job['id'], 'checkpoint_sha256': job['checkpoint_sha256'],
                'input_path': str(input_path.relative_to(ROOT)), 'input_sha256': sha(input_path),
                'classes': job['classes'], 'inference_contract': 'q1_raw_canonical_eval_fp32_v1'}
    if target.exists():
        meta = read(meta_path)
        if any(meta.get(k) != v for k, v in identity.items()) or sha(target) != meta['logits_sha256']:
            raise ValueError('Existing cache identity differs: ' + name)
        with np.load(target, allow_pickle=False) as d:
            return {k: d[k] for k in d.files}, meta
    with np.load(input_path, allow_pickle=False) as data:
        x = data['X']
        arrays = {k: data[k] for k in ['id', 'y', 'day', 'month'] if k in data.files}
    if x.shape != (len(arrays['y']), 3, 30) or not np.isfinite(x).all():
        raise ValueError('Input canonical shape/finite failure')
    checkpoint = torch.load(source_path(job['checkpoint_path']), map_location='cpu', weights_only=True)
    if checkpoint['meta']['classes'] != job['classes']:
        raise ValueError('Checkpoint class order mismatch')
    model = make_model(len(job['classes']), job['variant'], job['seed']).eval()
    model.load_state_dict(checkpoint['model'], strict=True)
    start = time.perf_counter()
    z = np.empty((len(x), len(job['classes'])), dtype=np.float32)
    for begin in range(0, len(x), 512):
        z[begin:begin+512] = model(torch.as_tensor(x[begin:begin+512], dtype=torch.float32)).numpy()
    if not np.isfinite(z).all():
        raise ValueError('Nonfinite inference')
    arrays['logits'] = z
    folder.mkdir(parents=True, exist_ok=True)
    with target.with_suffix('.tmp').open('wb') as f:
        np.savez_compressed(f, **arrays)
    target.with_suffix('.tmp').replace(target)
    meta = {**identity, 'created_utc': utc(), 'rows': len(x), 'inference_seconds': time.perf_counter()-start,
            'torch': str(torch.__version__), 'numpy': str(np.__version__), 'platform': platform.platform(),
            'device': 'cpu', 'threads': torch.get_num_threads(), 'nnpack': False, 'batch_size': 512,
            'code_sha256': sha(Path(__file__)), 'model_code_sha256': sha(Q1/'models.py'),
            'student_code_sha256': sha(Q1/'student_base.py'), 'logits_sha256': sha(target)}
    dump(meta_path, meta)
    print(json.dumps({'cached': name, 'job': job['id'], 'rows': len(x), 'seconds': meta['inference_seconds']}), flush=True)
    return arrays, meta


def validation():
    p = protocol(); rows = []
    for j in p['jobs']:
        a, meta = cached_logits(j, 'existing_validation', Q1 / 'inputs/google_only20_validation.npz')
        m = score(a['y'], a['logits'])
        old = np.load(Q1/'recovered'/j['id']/'validation_predictions.npz', allow_pickle=False)
        if not np.array_equal(a['id'], old['id']) or not np.array_equal(a['y'], old['y']):
            raise ValueError('Validation source order differs')
        disagreement = int((a['logits'].argmax(1) != old['pred']).sum())
        lp = a['logits'].astype(float)-logsumexp(a['logits'].astype(float), axis=1, keepdims=True)
        err = float(np.max(np.abs(lp[np.arange(len(a['y'])), a['y']] - old['true_logp'])))
        # Never conceal an implementation/backend discrepancy behind aggregate scores.
        if disagreement or err > 0.001:
            raise ValueError(f'Original validation parity failure: {j["id"]}, predictions={disagreement}, logp_error={err}')
        rows.append({'job': j['id'], 'argmax_disagreements': disagreement, 'max_true_logp_error': err,
                     'natural_macro_f1': m['natural_macro_f1'], 'uniform_macro_f1': m['uniform_macro_f1'],
                     'accuracy': m['accuracy'], 'n': m['n']})
    csv_write(OUT/'validation_parity.csv', rows)
    dump(OUT/'validation_verification.json', {'verified': True, 'created_utc': utc(), 'rows': rows})


def development():
    p, d = protocol(), contract()
    for j in p['jobs']:
        for name in ['tune', 'calibration_holdout']:
            cached_logits(j, name, d['sources'][name]['path'])


def effective_prior(j):
    a = np.asarray(j['training_class_counts'], dtype=float) * np.asarray(j['training_class_weights'], dtype=float)
    return a / a.sum()


def select():
    p, d = protocol(), contract()
    selected_path = OUT/'selection.json'
    if selected_path.exists():
        raise ValueError('Selection already frozen; do not overwrite')
    counts = np.asarray(d['prior_fit_eligible_counts'], dtype=float)
    prior = (counts + p['prior_smoothing_add_count']) / (counts.sum() + len(counts)*p['prior_smoothing_add_count'])
    selections, frontier = [], []
    for j in p['jobs']:
        a, meta = cached_logits(j, 'tune', d['sources']['tune']['path'])
        delta = np.log(prior) - np.log(effective_prior(j))
        candidates = []
        raw = score(a['y'], a['logits'])
        amendment_path=OUT/'guard_amendment.json'
        if amendment_path.exists():
            amendment=read(amendment_path)
            if amendment['guard_dataset']!='existing_validation':
                raise ValueError('Unknown guard amendment')
            guard,_=cached_logits(j,'existing_validation',Q1/'inputs/google_only20_validation.npz')
            guard_name='existing_validation'
        else:
            guard=a;guard_name='tune'
        raw_guard=score(guard['y'],guard['logits'])
        for alpha in p['alpha_grid']:
            m = score(a['y'], a['logits'] + alpha * delta)
            gm=score(guard['y'],guard['logits']+alpha*delta)
            good = gm['uniform_macro_f1'] >= raw_guard['uniform_macro_f1'] - 0.02 - 1e-12
            row = {'job': j['id'], 'variant': j['variant'], 'seed': j['seed'], 'alpha': alpha,
                   'feasible_uniform_drop_le2pp': good,'guard_dataset':guard_name,
                   'guard_uniform_macro_f1':gm['uniform_macro_f1'],
                   'guard_uniform_delta_pp':100*(gm['uniform_macro_f1']-raw_guard['uniform_macro_f1']),
                   **{k:m[k] for k in ['natural_macro_f1','uniform_macro_f1','accuracy','balanced_accuracy','nll']}}
            frontier.append(row); candidates.append(row)
        key = lambda r: (r['natural_macro_f1'], r['accuracy'], -r['alpha'])
        chosen = max([r for r in candidates if r['feasible_uniform_drop_le2pp']], key=key)
        unconstrained = max(candidates, key=key)
        z = a['logits'].astype(float); y = a['y']
        nll = lambda t: float(np.mean(logsumexp(z / t, axis=1) - z[np.arange(len(y)), y] / t))
        fit = minimize_scalar(nll, bounds=tuple(p['temperature_diagnostic']['bounds']), method='bounded',
                              options={'xatol': 1e-5, 'maxiter': 40})
        temperature = float(fit.x) if fit.success and fit.fun < nll(1.) else 1.
        if not np.array_equal(z.argmax(1), (z/temperature).argmax(1)):
            raise ValueError('Positive temperature changed argmax')
        selections.append({'job':j['id'], 'variant':j['variant'], 'seed':j['seed'],
                           'selected_alpha':chosen['alpha'], 'unconstrained_alpha':unconstrained['alpha'],
                           'delta_log_prior':delta.tolist(), 'target_prior':prior.tolist(),
                           'effective_prior':effective_prior(j).tolist(), 'temperature_nll':temperature,
                           'temperature_optimizer_success':bool(fit.success), 'tune_logit_sha256':meta['logits_sha256'],
                           'selected_tune':chosen, 'unconstrained_tune':unconstrained})
    csv_write(OUT/'tune_frontier.csv', frontier)
    dump(selected_path, {'frozen_utc':utc(), 'protocol_sha256':sha(OUT/'protocol.json'),
                        'data_contract_sha256':sha(OUT/'data_contract.json'), 'code_sha256':sha(Path(__file__)),
                        'guard_amendment_sha256':sha(OUT/'guard_amendment.json') if (OUT/'guard_amendment.json').exists() else None,
                        'selection_without_holdout_or_AprilMay_labels':True, 'selections':selections})
    print(json.dumps({'selection_frozen': True, 'selected_alpha':{r['job']:r['selected_alpha'] for r in selections}}),flush=True)


def evaluation_sources(d):
    yield 'calibration_holdout', d['sources']['calibration_holdout']['path']
    for month in ['202504','202505']:
        yield month, str((ROOT/'experiments/2026-11-01_student_improvements/evaluation_inputs'/f'google_only20_{month}.npz').relative_to(ROOT))


def evaluate():
    p, d = protocol(), contract()
    selected = read(OUT/'selection.json')
    if selected['protocol_sha256'] != sha(OUT/'protocol.json') or selected['data_contract_sha256'] != sha(OUT/'data_contract.json'):
        raise ValueError('Postselection contract changed')
    if selected.get('guard_amendment_sha256') != (sha(OUT/'guard_amendment.json') if (OUT/'guard_amendment.json').exists() else None):
        raise ValueError('Guard amendment changed after selection')
    allrows, classrows, cmrows, pairedrows, records = [], [], [], [], []
    lookup = {r['job']:r for r in selected['selections']}
    for name, src in evaluation_sources(d):
        for j in p['jobs']:
            a, meta = cached_logits(j, name, src)
            s = lookup[j['id']];delta = np.asarray(s['delta_log_prior'])
            policies = {'raw':(0,1.), 'selected_prior':(s['selected_alpha'],1.),
                        'unconstrained_prior':(s['unconstrained_alpha'],1.), 'full_prior':(1.,1.),
                        'temperature_only':(0,s['temperature_nll'])}
            # Original-population priors are fixed references, not selectable candidates.
            for prior_name, counts in d.get('raw_prior_sensitivity_counts', {}).items():
                counts=np.asarray(counts,dtype=float);pp=(counts+.5)/(counts.sum()+.5*len(counts))
                policies['raw_population_'+prior_name] = (1.,1.)
            rawpred=a['logits'].argmax(1)
            if name in ['202504','202505']:
                with np.load(Q1/'evaluation'/j['id']/name/'predictions.npz',allow_pickle=False) as old:
                    if old['predicted_label'].shape!=rawpred.shape:
                        raise ValueError('Old monthly reference size mismatch')
                    reference_disagreement=int((old['predicted_label']!=rawpred).sum())
            else:reference_disagreement=None
            for policy,(alpha,temp) in policies.items():
                if policy.startswith('raw_population_'):
                    counts=np.asarray(d['raw_prior_sensitivity_counts'][policy.removeprefix('raw_population_')],dtype=float)
                    pp=(counts+.5)/(counts.sum()+.5*len(counts));dd=np.log(pp)-np.log(effective_prior(j))
                else:dd=delta
                z=a['logits']/temp+alpha*dd
                m=score(a['y'],z);pred=z.argmax(1)
                ident={'dataset':name,'job':j['id'],'variant':j['variant'],'seed':j['seed'],'policy':policy,'alpha':alpha,'temperature':temp}
                allrows.append({**ident,**{k:m[k] for k in ['n','natural_macro_f1','uniform_macro_f1','accuracy','balanced_accuracy','nll','brier','ece15']}})
                records.append({**ident,**m,'logits_sha256':meta['logits_sha256'],
                                'baseline_original_prediction_disagreements':reference_disagreement})
                for c,cl in enumerate(j['classes']):
                    classrows.append({**ident,'service':cl,'support':m['support'][c],
                        'precision':m['precision'][c],'recall':m['recall'][c],'natural_f1':m['per_class_f1'][c]})
                if policy in ['raw','selected_prior','unconstrained_prior','full_prior']:
                    for actual in range(len(j['classes'])):
                        for predicted in range(len(j['classes'])):
                            if actual!=predicted:
                                cmrows.append({**ident,'actual':j['classes'][actual],'predicted':j['classes'][predicted],
                                               'false_positive_flows':m['confusion'][actual][predicted]})
                    corrected=(rawpred!=a['y'])&(pred==a['y']);broken=(rawpred==a['y'])&(pred!=a['y'])
                    pairedrows.append({**ident,'corrected_count':int(corrected.sum()),'broken_count':int(broken.sum()),
                                       'prediction_changes':int((pred!=rawpred).sum())})
            print(json.dumps({'evaluated':name,'job':j['id']}),flush=True)
    csv_write(OUT/'results.csv',allrows);csv_write(OUT/'class_results.csv',classrows)
    csv_write(OUT/'false_positive_sources.csv',cmrows);csv_write(OUT/'paired_correction_changes.csv',pairedrows)
    dump(OUT/'results.json',{'completed':True,'created_utc':utc(),'selection_sha256':sha(OUT/'selection.json'),
                           'protocol_sha256':sha(OUT/'protocol.json'),'data_contract_sha256':sha(OUT/'data_contract.json'),
                           'records':records,'all_uniform_metrics_independently_weighted_confusion_checked':True})


def main():
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['validation','development','select','evaluate'])
    args=parser.parse_args();configure()
    globals()[args.stage]()


if __name__=='__main__':main()
