"""Descriptive global-threshold feasibility on already observed development scores.

This is label-informed diagnosis, not calibration, model selection, or a passed
advance criterion. No model is forwarded and no operating point is adopted.
"""
from pathlib import Path
import hashlib
import json
import numpy as np

HERE = Path(__file__).resolve().parent
readout_path = HERE / 'readout.json'
d = json.loads(readout_path.read_text())
gate = d['calibration']['accept_threshold']
groups = {'native_development': [r for r in d['cohorts']['native']['rows'] if r['split'] == 'development']}
groups.update({c: d['cohorts'][c]['rows'] for c in ['202505', 'QUIC22_Week47']})


def arrays(rows, arm):
    y = np.array([r['y'] for r in rows])
    score = np.array([r['models'][arm]['entropy_score'] for r in rows])
    correct = np.array([r['models'][arm]['argmax_index'] for r in rows]) == y
    return y, score, correct


def counts(rows, arm, threshold):
    y, score, correct = arrays(rows, arm)
    accepted = score >= threshold
    return dict(correct_accepts=int((accepted & correct & (y >= 0)).sum()),
                wrong_accepts=int((accepted & ~correct & (y >= 0)).sum()),
                unknown_accepts=int((accepted & (y < 0)).sum()))


out = {}
for before, after in [('B', 'C'), ('B_last', 'C_last')]:
    baseline = {name: counts(rows, before, gate) for name, rows in groups.items()}
    all_scores = np.array([r['models'][after]['entropy_score'] for rs in groups.values() for r in rs])
    # Every possible acceptance set for a shared scalar threshold, including
    # all-reject. nextafter implements the score>=threshold boundary exactly.
    thresholds = np.unique(np.r_[0., gate, np.nextafter(all_scores, np.inf)])
    unknown_ok = np.ones(len(thresholds), dtype=bool)
    source_ok = unknown_ok.copy()
    by_cohort = {}
    for name, rows in groups.items():
        y, score, correct = arrays(rows, after)
        accepted = score[None, :] >= thresholds[:, None]
        known_correct = (accepted & (correct & (y >= 0))[None, :]).sum(1)
        unknown = (accepted & (y < 0)[None, :]).sum(1)
        unknown_ok &= unknown <= baseline[name]['unknown_accepts']
        if name != 'native_development':
            source_ok &= known_correct >= baseline[name]['correct_accepts'] - 2
        by_cohort[name] = dict(correct=known_correct, unknown=unknown)
    native = groups['native_development']
    native_correct = by_cohort['native_development']['correct']
    gain_classes = np.zeros(len(thresholds), dtype=int)
    for service in sorted({r['service'] for r in native if r['y'] >= 0}):
        rows = [r for r in native if r['service'] == service]
        y, score, correct = arrays(rows, after)
        class_correct = ((score[None, :] >= thresholds[:, None]) & correct[None, :]).sum(1)
        gain_classes += class_correct > counts(rows, before, gate)['correct_accepts']
    _, _, correct_before = arrays(native, before)
    _, _, correct_after = arrays(native, after)
    raw_ok = int(correct_after.sum()) >= int(correct_before.sum())
    native_ok = (native_correct >= baseline['native_development']['correct_accepts'] + 2) & (gain_classes >= 2) & raw_ok
    feasible = unknown_ok & source_ok & native_ok
    idx = np.flatnonzero(feasible)
    unknown_idx = np.flatnonzero(unknown_ok)
    first_unknown = int(unknown_idx[0])
    full = [dict(threshold=float(t), unknown_budget_ok=bool(unknown_ok[i]),
                 source_retention_ok=bool(source_ok[i]), native_gain_ok=bool(native_ok[i]),
                 jointly_feasible_on_observed_data=bool(feasible[i]),
                 counts={name: counts(rows, after, t) for name, rows in groups.items()})
            for i, t in enumerate(thresholds)]
    out[after] = dict(control=before, control_threshold=gate, control_counts=baseline,
        fixed_candidate_counts={name: counts(rows, after, gate) for name, rows in groups.items()},
        candidate_thresholds_examined=len(thresholds), joint_feasible_exists=bool(len(idx)),
        feasible_representatives=len(idx),
        first_feasible_diagnostic_point=full[int(idx[0])] if len(idx) else None,
        last_feasible_diagnostic_point=full[int(idx[-1])] if len(idx) else None,
        first_unknown_budget_diagnostic_point=full[first_unknown],
        max_native_correct_under_unknown_budget=int(native_correct[unknown_ok].max()),
        frontier=full)

ranking = {}
for cohort, rows in groups.items():
    ranking[cohort] = {}
    for arm in ['A', 'B', 'C', 'B_last', 'C_last']:
        y, score, _ = arrays(rows, arm)
        known, unknown = score[y >= 0], score[y < 0]
        ranking[cohort][arm] = float(((known[:, None] > unknown[None, :]).astype(float)
            + .5 * (known[:, None] == unknown[None, :])).mean())

result = dict(status='descriptive_diagnosis_complete', analysis='One shared scalar threshold per candidate across all three observed cohorts; controls stay at original fixed gate.',
    original_advance_decisions_unchanged=d['decisions'], models=out,
    known_unknown_pairwise_auroc=ranking,
    auroc_definition='Fraction of known/unknown score pairs with known score higher, with half credit for ties; includes misclassified known rows as known. No confidence interval or significance claim.',
    new_training=0, new_inference=0, new_calibration=0, adopted_threshold=None,
    limitations=['These thresholds use development labels and are not valid independent calibration or test results.',
                 'Feasibility is descriptive of these finite observed inputs only; the original fixed-gate failures remain failures.',
                 'Threshold changes cannot repair a wrong argmax or establish native/source input producer equivalence.',
                 'The native sample has 9 known and 6 unknown connections; shared sessions and a single physical network limit interpretation.'],
    sources_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in [readout_path, Path(__file__)]})
(HERE / 'score_diagnosis.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
print(json.dumps({k: {key: value for key, value in v.items() if key != 'frontier'} for k, v in out.items()}, indent=2))
