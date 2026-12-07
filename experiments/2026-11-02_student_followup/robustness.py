"""Six fixed SIZE perturbations on matched Jan/Apr subsets, inference only.

These are synthetic sensitivity probes, not actual temporal drift or adversarial
optimization.  Every checkpoint was selected with February validation beforehand.
Only SIZE changes.  DIR, IPT, original validity, source labels and order persist.
"""
import json
import platform
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from evaluate import (HERE, PREVIOUS, array_digest, digest, dump,
                      expected_runs, gpu_lock, infer, load_model, load_source,
                      metrics, parity_check, save_npz, summaries, validate_frozen_sources)

MONTHS = ['202501', '202504']
CONDITIONS = ['clean', 'round32', 'jitter16', 'one_random_packet16',
              'all_size_plus16', 'zero_size']
SEED = 20261102


def subset_indices(y, classes):
    # This exactly reproduces the earlier January probe's per-cohort selection.
    rng = np.random.default_rng(SEED)
    result = np.concatenate([rng.permutation(np.flatnonzero(y == label))[:200]
                             for label in range(classes)])
    result.sort()
    return result


def perturb(x, condition):
    if condition not in CONDITIONS:
        raise ValueError(f'Unknown perturbation: {condition}')
    out = x.copy()
    valid = x[:, 1] != 0
    rng = np.random.default_rng(SEED)  # Explicit common random numbers, independent of checkpoint.
    if condition == 'round32':
        out[:, 2] = np.where(valid, np.clip(np.rint(x[:, 2]/32)*32, 1, 1500), x[:, 2])
    elif condition == 'jitter16':
        noise = rng.integers(-16, 17, size=x[:, 2].shape)
        out[:, 2] = np.where(valid, np.clip(x[:, 2] + noise, 1, 1500), x[:, 2])
    elif condition == 'one_random_packet16':
        for i in range(len(x)):
            positions = np.flatnonzero(valid[i])
            if len(positions):
                position = int(rng.choice(positions))
                delta = int(rng.choice([-16, 16]))
                out[i, 2, position] = np.clip(int(x[i, 2, position]) + delta, 1, 1500)
    elif condition == 'all_size_plus16':
        out[:, 2] = np.where(valid, np.clip(x[:, 2] + 16, 1, 1500), x[:, 2])
    elif condition == 'zero_size':
        out[:, 2] = np.where(valid, 0, x[:, 2])
    if not np.array_equal(x[:, :2], out[:, :2]):
        raise ValueError('A SIZE perturbation changed IPT or DIR')
    if not np.array_equal(out[:, 2][~valid], x[:, 2][~valid]):
        raise ValueError('A SIZE perturbation changed padding')
    delta = out[:, 2].astype(float)-x[:, 2].astype(float)
    changed = (delta != 0) & valid
    count = int(valid.sum())
    info = dict(condition=condition, valid_packets=count,
                changed_packets=int(changed.sum()),
                changed_packet_fraction=float(changed.sum()/count) if count else 0.,
                changed_flows=int(changed.any(1).sum()),
                changed_flow_fraction=float(changed.any(1).mean()) if len(x) else 0.,
                maximum_size_change_bytes=float(abs(delta).max()) if delta.size else 0.,
                mean_absolute_change_per_valid_packet=float(abs(delta)[valid].mean()) if count else 0.,
                transformed_input_sha256=array_digest(out),
                random_seed=SEED if condition in ['jitter16', 'one_random_packet16'] else None)
    if condition not in ['zero_size', 'clean'] and info['maximum_size_change_bytes'] > 16:
        raise ValueError('Size perturbation exceeded declared 16-byte bound')
    return out, info


def reuse_metrics(path, identity):
    if not path.exists():
        return None
    record = json.loads(path.read_text())
    for field, value in identity.items():
        if record.get(field) != value:
            raise ValueError(f'Existing robustness identity changed: {path}: {field}')
    if digest(path.parent/'predictions.npz') != record['predictions_sha256']:
        raise ValueError('Existing robustness predictions changed')
    if [r['condition'] for r in record['conditions']] != CONDITIONS:
        raise ValueError('Incomplete robustness conditions')
    return record


def main():
    evaluation_status = json.loads((HERE/'evaluation/status.json').read_text())
    if evaluation_status['state'] != 'completed':
        raise RuntimeError('Complete monthly evaluation before running robustness')
    if not torch.backends.mps.is_available():
        raise RuntimeError('Apple GPU MPS unavailable; no silent CPU fallback')
    lock = gpu_lock()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    validate_frozen_sources()
    protocol = json.loads((HERE/'protocol.json').read_text())
    protocol_hash = digest(HERE/'protocol.json')
    if evaluation_status['completed'] != protocol['planned_fits']*3:
        raise ValueError('Monthly evaluation count differs from frozen protocol')
    expected_models = protocol['planned_fits']*len(MONTHS)
    expected_conditions = expected_models*len(CONDITIONS)
    out = HERE/'robustness'
    out.mkdir(exist_ok=True)
    code_hashes = {p.name: digest(p) for p in [Path(__file__), HERE/'evaluate.py',
                                              HERE/'followup_models.py', HERE/'prefix_stats.py']}
    old_probe_path = PREVIOUS/'size_sensitivity.json'
    old_probe = json.loads(old_probe_path.read_text()) if old_probe_path.exists() else None
    started = time.time()
    model_records = []
    dump(out/'environment.json', dict(torch=str(torch.__version__), numpy=str(np.__version__),
         python=platform.python_version(), platform=platform.platform(), device='Apple GPU MPS',
         cpu_threads=1, started_utc=datetime.now(timezone.utc).isoformat(),
         protocol_sha256=protocol_hash, code_hashes=code_hashes))
    try:
        for cohort, specification in protocol['cohorts'].items():
            if cohort not in protocol['runs_by_cohort']:
                continue
            classes = len(specification['classes'])
            for month in MONTHS:
                source, source_meta = load_source(cohort, month)
                indices = subset_indices(source['y'], classes)
                x, y, ids = source['X'][indices], source['y'][indices], source['id'][indices]
                if month == '202501' and old_probe is not None:
                    if ids.tolist() != old_probe['indices'][cohort]['ids']:
                        raise ValueError('January probe IDs differ from previous size sensitivity probe')
                subset = dict(cohort=cohort, month=month, classes=specification['classes'],
                              n=len(ids), seed=SEED, cap_per_class=200,
                              indices=indices.tolist(), ids=ids.tolist(),
                              support=np.bincount(y, minlength=classes).tolist(),
                              subset_id_sha256=array_digest(ids), subset_y_sha256=array_digest(y),
                              subset_X_sha256=array_digest(x), **source_meta)
                subset_path = out/f'{cohort}_{month}_subset.json'
                if subset_path.exists() and json.loads(subset_path.read_text()) != subset:
                    raise ValueError('Existing probe subset differs')
                dump(subset_path, subset)
                subset_hash = digest(subset_path)
                transformed = {condition: perturb(x, condition) for condition in CONDITIONS}
                # Parent population is no longer needed; only the fixed subset remains in memory.
                del source
                for variant, seed, run in expected_runs(protocol, cohort):
                    model, fitted, checkpoint_hash = load_model(protocol, cohort, variant, seed)
                    monthly_dir = HERE/'evaluation'/cohort/month/run
                    monthly = json.loads((monthly_dir/'metrics.json').read_text())
                    if (monthly['checkpoint_sha256'] != checkpoint_hash or
                            monthly['source_sha256'] != source_meta['source_sha256'] or
                            monthly['protocol_sha256'] != protocol_hash or
                            monthly['code_hashes']['followup_models.py'] != code_hashes['followup_models.py']):
                        raise ValueError('Monthly reference identity differs from probe')
                    if digest(monthly_dir/'predictions.npz') != monthly['predictions_sha256']:
                        raise ValueError('Monthly prediction artifact changed')
                    with np.load(monthly_dir/'predictions.npz', allow_pickle=False) as predictions:
                        reference = predictions['predicted_label'][indices]
                    identity = dict(cohort=cohort, month=month, run=run, variant=variant, seed=seed,
                                    checkpoint_sha256=checkpoint_hash, protocol_sha256=protocol_hash,
                                    code_hashes=code_hashes, subset_sha256=subset_hash,
                                    monthly_metrics_sha256=digest(monthly_dir/'metrics.json'),
                                    **source_meta)
                    destination = out/cohort/month/run
                    destination.mkdir(parents=True, exist_ok=True)
                    reused = reuse_metrics(destination/'metrics.json', identity)
                    if reused is not None:
                        model_records.append(reused)
                        del model
                        continue
                    clean_stats = summaries(x, fitted)
                    parity_error = parity_check(model, x, clean_stats)
                    all_predictions, all_logp, conditions = [], [], []
                    clean_prediction = None
                    agreement = None
                    near_ties = []
                    timer = time.perf_counter()
                    for condition in CONDITIONS:
                        altered, change_info = transformed[condition]
                        # A summary branch must see summaries of the same altered
                        # PPI. Keeping clean summaries would leak unperturbed SIZE.
                        stats = clean_stats if condition == 'clean' else summaries(altered, fitted)
                        if condition == 'clean':
                            pred, logp, margins = infer(model, altered, y, stats, return_margins=True)
                            clean_prediction = pred
                            mismatches = np.flatnonzero(pred != reference)
                            agreement = float(np.mean(pred == reference))
                            for index in mismatches:
                                near_ties.append(dict(id=int(ids[index]),
                                     full_prediction=int(reference[index]), subset_prediction=int(pred[index]),
                                     subset_top2_logit_margin=float(margins[index])))
                            if len(mismatches) and np.max(margins[mismatches]) > 1e-4:
                                raise ValueError(f'Clean subset differs from monthly predictions beyond near ties: {cohort}/{month}/{run}')
                        else:
                            pred, logp = infer(model, altered, y, stats)
                        all_predictions.append(pred.astype(np.uint8))
                        all_logp.append(logp.astype(np.float32))
                        conditions.append(dict(**change_info, n=len(y),
                            flip_rate=float(np.mean(pred != clean_prediction)),
                            gt_cross_entropy=float(-logp.mean()),
                            metrics=metrics(y, pred, classes)))
                    save_npz(destination/'predictions.npz',
                             conditions=np.asarray(CONDITIONS), predicted_label=np.stack(all_predictions),
                             true_log_probability=np.stack(all_logp), id=ids, y=y)
                    record = dict(**identity, completed=True, classes=specification['classes'],
                                  parameters=fitted['parameters'], inference_parameters=fitted['inference_parameters'],
                                  n=len(y), cpu_mps_logit_max_error=parity_error,
                                  clean_full_evaluation_agreement=agreement,
                                  floating_point_near_tie_disagreements=near_ties,
                                  predictions_sha256=digest(destination/'predictions.npz'),
                                  conditions=conditions, inference_seconds=time.perf_counter()-timer)
                    dump(destination/'metrics.json', record)
                    model_records.append(record)
                    dump(out/'status.json', dict(state='running', completed_model_months=len(model_records),
                         expected_model_months=expected_models, completed_conditions=len(model_records)*len(CONDITIONS),
                         expected_conditions=expected_conditions, current=f'{cohort}/{month}/{run}',
                         elapsed_seconds=time.time()-started))
                    print(json.dumps(dict(cohort=cohort, month=month, run=run, n=len(y),
                         clean_agreement=agreement, seconds=record['inference_seconds'])), flush=True)
                    del model, clean_stats
                del transformed, x, y, ids
                torch.mps.empty_cache()
        if len(model_records) != expected_models:
            raise ValueError('Robustness model/month count differs from frozen protocol')
        dump(out/'results.json', dict(completed=True, model_months=len(model_records),
             input_evaluations=len(model_records)*len(CONDITIONS), records=model_records,
             conditions=CONDITIONS, elapsed_seconds=time.time()-started,
             protocol_sha256=protocol_hash, code_hashes=code_hashes,
             limitations=[
                 'Post-hoc synthetic sensitivity, not an untouched confirmation test or actual temporal shift.',
                 'round32, jitter16, and all_size_plus16 may change most packets simultaneously; compare the single-packet probe separately.',
                 'zero_size is extreme out-of-distribution input. Embedding index0 is normally padding, but DIR remains valid here.',
                 'Prefix summary features are recomputed from perturbed PPI and standardized with original train-only scaling.',
                 'No test conditions select or refit a checkpoint; all checkpoints were selected by February validation.',
                 'A clean subset and the full-population MPS pass may have rare floating-point near ties; exact IDs and logit margins are recorded.'
             ]))
        dump(out/'status.json', dict(state='completed', completed_model_months=len(model_records),
             expected_model_months=expected_models, completed_conditions=len(model_records)*len(CONDITIONS),
             expected_conditions=expected_conditions, elapsed_seconds=time.time()-started))
    except Exception:
        reason = traceback.format_exc()
        dump(out/'status.json', dict(state='failed', completed_model_months=len(model_records),
             expected_model_months=expected_models, completed_conditions=len(model_records)*len(CONDITIONS),
             expected_conditions=expected_conditions, reason=reason, elapsed_seconds=time.time()-started))
        raise
    finally:
        lock.close()


if __name__ == '__main__':
    main()
