"""A bounded, predeclared comparison. Keeps historical experiments untouched."""
import csv
import json
import math
import time

import numpy as np
import torch
from detector import Detector, HERE, ROOT, PREP, SOURCE, STRESS, sha, write_json


def keys(x):
    return {row.tobytes() for row in np.asarray(x, dtype='<i4')}


def run():
    if (HERE / 'results.json').exists() or (HERE / 'policy.json').exists():
        raise FileExistsError('Frozen output exists. Preserve it; do not silently rerun or retune.')
    started = time.monotonic()
    detector = Detector()
    with np.load(PREP / 'main_seed201.npz') as z:
        keep = z['rank'] < 200
        train_x, train_ids = z['X'][keep], z['id'][keep]
    with np.load(PREP / 'validation.npz') as z:
        cal_x, cal_ids = z['X'], z['id']
    print('Extracting 4,000 training reference features', flush=True)
    _, bank = detector.features(train_x)
    detector.bank = torch.from_numpy(bank)
    np.savez_compressed(HERE / 'reference.npz', features=bank, ids=train_ids)
    print('Calibrating on 4,000 February registered flows', flush=True)
    cal_logits, cal_features = detector.features(cal_x)
    cal_scores = detector.scores(cal_logits, cal_features)
    # Accept ties. Reject at most 5% of the calibration records.
    thresholds = {'msp': float(np.sort(cal_scores['msp'])[len(cal_x)-math.ceil(.95*len(cal_x))]),
                  'knn': float(np.sort(cal_scores['knn'])[math.ceil(.95*len(cal_x))-1])}
    policy = dict(model='I_KD_50_s201', model_path=detector.record['path'],
        model_sha256=detector.record['sha256'], classes=detector.classes,
        reference_sha256=sha(HERE / 'reference.npz'), protocol_sha256=sha(HERE / 'PROTOCOL.md'),
        detector_sha256=sha(HERE / 'detector.py'), evaluator_sha256=sha(HERE / 'evaluate.py'),
        training_sha256=sha(PREP / 'main_seed201.npz'), calibration_sha256=sha(PREP / 'validation.npz'),
        k=5, calibration_target_acceptance=.95, thresholds=thresholds,
        calibration_n=len(cal_x), reference_n=len(bank), default_method='knn',
        calibration_acceptance={k: float(np.mean(v <= thresholds[k] if k == 'knn' else v >= thresholds[k])) for k,v in cal_scores.items()})
    write_json(HERE / 'policy.json', policy)
    detector.policy = policy
    print('Thresholds frozen', thresholds, flush=True)
    sample = json.loads((SOURCE / 'sample.json').read_text())
    source_path = SOURCE / 's_202505.npz'
    if sha(source_path) != sample['cohort_sha256']:
        raise ValueError('Source hash mismatch')
    with np.load(source_path) as z:
        x, y, ids = z['X'], z['y'].astype(int), z['id']
    rng = np.random.default_rng(20261118)
    take, weights = [], []
    for c in range(len(sample['classes'])):
        pool = np.flatnonzero(y == c)
        selected = np.sort(rng.choice(pool, min(200, len(pool)), replace=False))
        take.extend(selected.tolist())
        weights.extend([sample['eligible_by_class'][c]/len(selected)]*len(selected))
    take, w = np.array(take), np.array(weights)
    x, y, ids = x[take], y[take], ids[take]
    if np.isin(ids, np.r_[train_ids,cal_ids]).any() or keys(x) & (keys(train_x)|keys(cal_x)):
        raise ValueError('Evaluation overlaps reference or calibration')
    names = np.array(sample['classes'])[y]
    known = np.isin(names, detector.classes)
    bg = np.array([name.endswith('background') for name in names])
    print(f'Evaluating {len(x)} May flows ({known.sum()} registered, {(~known).sum()} unregistered)', flush=True)
    logits, features = detector.features(x)
    scores = detector.scores(logits, features)
    pred = logits.argmax(1)
    predicted_names = np.array(detector.classes)[pred]
    methods = {}
    for method, score in scores.items():
        review = score > thresholds[method] if method == 'knn' else score < thresholds[method]
        groups = {}
        for label, mask in {'known20':known, 'unknown33':~known, 'unknown_named30':~known & ~bg, 'unknown_background3':bg}.items():
            rate = float(np.sum(w[mask]*review[mask])/w[mask].sum())
            groups[label] = dict(n=int(mask.sum()), alerted=int(review[mask].sum()),
                weighted_review_rate=rate, raw_review_rate=float(review[mask].mean()),
                weighted_eligible=float(w[mask].sum()))
        methods[method] = dict(groups=groups, known_alerts_per_1000=1000*groups['known20']['weighted_review_rate'],
            unknown_miss_rate=1-groups['unknown33']['weighted_review_rate'],
            unknown_named_miss_rate=1-groups['unknown_named30']['weighted_review_rate'])
    knn = methods['knn']
    passed = knn['known_alerts_per_1000'] <= 100 and knn['unknown_named_miss_rate'] <= .5
    result = dict(status='complete', n=len(x), sample_seed=20261118, per_class_cap=200,
        scope='Existing May S reused for exploratory comparison; one model seed; not a new independent test or maliciousness evaluation.',
        default_method='knn', pilot_gate_passed=passed, methods=methods,
        registered_accuracy=float(np.sum(w[known]*(predicted_names[known]==names[known]))/w[known].sum()),
        source_sha256=sha(source_path), policy_sha256=sha(HERE/'policy.json'),
        no_reference_calibration_overlap=True, seconds=time.monotonic()-started)
    write_json(HERE / 'results.json', result)
    np.savez_compressed(HERE/'evaluation.npz', X=x, y=y, ids=ids, weight=w, source_index=take,
        pred=pred, msp=scores['msp'], knn=scores['knn'])
    write_json(HERE/'labels.json', sample['classes'])
    with (HERE/'per_service.csv').open('w') as f:
        writer=csv.writer(f);writer.writerow(['service','group','n','msp_review_rate','knn_review_rate'])
        for c, name in enumerate(sample['classes']):
            mask=y==c
            writer.writerow([name,'registered' if name in detector.classes else 'unregistered',int(mask.sum()),
                float(np.mean(scores['msp'][mask]<thresholds['msp'])),float(np.mean(scores['knn'][mask]>thresholds['knn']))])
    # Balanced teaching cases, intentionally selected after scoring; never a performance estimate.
    review=scores['knn']>thresholds['knn']
    cases=[]
    for group,mask in [('registered_accepted',known&~review),('unregistered_flagged',~known&review),
                       ('registered_flagged',known&review),('unregistered_missed',~known&~review)]:
        indices=np.flatnonzero(mask)
        chosen=[]; seen=set()
        for i in indices:
            if names[i] not in seen:
                chosen.append(int(i));seen.add(names[i])
            if len(chosen)==6:break
        for i in indices:
            if len(chosen)>=6:break
            if int(i) not in chosen:chosen.append(int(i))
        cases.extend(dict(index=i,case=group) for i in chosen)
    rng.shuffle(cases)
    write_json(HERE/'demo_cases.json', dict(selection='Up to six examples per registered/unregistered × alerted/accepted group; selected after scoring, not representative traffic.', cases=cases))
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__=='__main__':
    run()
