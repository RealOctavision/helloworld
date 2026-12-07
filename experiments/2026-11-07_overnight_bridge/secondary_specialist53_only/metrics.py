"""Score fixed specialist routes on paired all-53 flows; lock development choices before retrospective readout."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
D = HERE.parent
ROOT = D.parents[1]
sys.path.insert(0, str(D / "secondary_route53"))
from assess import append_service, cm_by_day, score, series

DEVELOPMENT = ("val202409", "val202411")
EVALUATION = ("xs_202504", "xs_202505", "fresh_s_may")
SEEDS = (501, 502)
ROLES = ("teacher", "student")
SCOPES = ("google", "nongoogle", "both")
MODES = ("blend", "hard")
GUARDS = ("guard", "free")
REFERENCE = {"teacher": "teacher_fusion", "student": "student447_archived"}
METRICS = ("natural", "uniform", "accuracy", "H_precision", "H_recall", "H_FP_per_100k")
H = 15
C = 53


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def csvwrite(filename, rows):
    dest = HERE / filename
    temp = dest.with_suffix('.tmp')
    with temp.open("w", newline="") as file:
        wr = csv.DictWriter(file, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    temp.replace(dest)


def taxonomy():
    manifest = ROOT / 'side_experiments/2026-11-06_overnight53/data_m/expanded_manifest.json'
    labels = json.loads(manifest.read_text())['classes']
    groups = json.loads((ROOT / 'side_experiments/2026-11-05_temporal_robustness/protocol.json').read_text())['cohorts']
    region = np.zeros(C, dtype='i1')
    for group, name in enumerate(('google20', 'nongoogle13'), start=1):
        ids = groups[name]['codes']
        assert np.all(region[ids] == 0)
        assert [labels[i] for i in ids] == groups[name]['classes']
        region[ids] = group
    assert len(labels) == C and labels[H] == 'google-hangouts' and region[H] == 1
    return labels, region


def region_mask(region, scope):
    if scope == 'both':
        return region != 0
    return region == {'google': 1, 'nongoogle': 2}[scope]


def error_placement(y, initial, w, region, scope):
    eligible, wrong = region_mask(region, scope), initial != y
    correct_region = eligible[y] & (region[y] == region[initial])
    masked_by_hang_guard = (initial == H) | (y == H)
    masks = {
        'all_baseline_errors': wrong,
        'target_denominator': wrong & eligible[y],
        'target_in_right_specialist': wrong & correct_region,
        'target_wrong_route': wrong & eligible[y] & ~correct_region,
        'target_right_route_guard_can_change': wrong & correct_region & ~masked_by_hang_guard,
        'true_outside_specialist': wrong & ~eligible[y],
        'outside_wrongly_routed_to_specialist': wrong & ~eligible[y] & eligible[initial],
    }
    assert np.array_equal(masks['target_denominator'], masks['target_in_right_specialist'] | masks['target_wrong_route'])
    total = w[wrong].sum()
    targets = w[masks['target_denominator']].sum()
    return [dict(group=name, rows=int(mask.sum()), weighted=w[mask].sum(),
                 pct_all_errors=100*w[mask].sum()/total,
                 pct_target_errors=100*w[mask].sum()/targets if name.startswith('target') and targets else '')
            for name, mask in masks.items()]


def add_ci(rows, key, delta):
    for metric in METRICS:
        values = delta[metric]
        finite = values[1:][np.isfinite(values[1:])]
        lo, hi = np.quantile(finite, [.025, .975]) if len(finite) else (None, None)
        rows.append(dict(**key, metric=metric, change=values[0], low=lo, high=hi,
                         valid_bootstraps=len(finite), draws=len(values)-1))


def selection(summary):
    picks = {}
    for role in ROLES:
        picks[role] = {}
        for scope in SCOPES:
            candidates = {}
            for mode in MODES:
                matched = [r for r in summary if r['role'] == role and r['scope'] == scope and r['mode'] == mode
                           and r['guard'] == 'guard' and r['population'] in DEVELOPMENT]
                assert {(r['population'], r['seed']) for r in matched} == {(p, s) for p in DEVELOPMENT for s in SEEDS} and len(matched) == 4
                ok = [r['delta_natural'] > 0 and r['delta_uniform'] >= -0.30-1e-9 and
                      r['delta_H_precision'] >= -1e-9 and r['delta_H_recall'] >= -1e-9 and r['H_changed'] == 0 for r in matched]
                candidates[mode] = dict(passed=int(sum(ok)), total=len(ok), all=all(ok),
                    cells=[dict(population=r['population'], seed=r['seed'], delta_natural=r['delta_natural'],
                                delta_uniform=r['delta_uniform'], passed=bool(yes)) for r, yes in zip(matched, ok)])
            chosen = next((m for m in MODES if candidates[m]['all']), 'baseline')
            picks[role][scope] = dict(chosen=chosen, candidates=candidates)
    return picks


def evaluate(pops, stage):
    labels, regions = taxonomy()
    scores, services, placement, intervals = [], [], [], []
    fingerprints = {}
    for pop in pops:
        delta_by_seeds = defaultdict(list)
        rawpanel = D / 'errors/hangouts53/data' / f'{pop}.npz'
        with np.load(rawpanel, allow_pickle=False) as src:
            meta = {k: src[k] for k in ('id', 'y', 'day', 'weight')}
        for seed in SEEDS:
            path = HERE / 'predictions' / f'{pop}_{seed}.npz'
            fingerprints[path.name] = digest(path)
            with np.load(path, allow_pickle=False) as z:
                for field, values in meta.items():
                    np.testing.assert_array_equal(z[field], values)
                y, w, days = meta['y'].astype('i8'), meta['weight'].astype('f8'), meta['day']
                assert np.min(y) == 0 and np.max(y) == C-1 and np.all(np.bincount(y, minlength=C)>0)
                assert len(y) == len(np.unique(meta['id'])) and np.all(w > 0) and np.isfinite(w).all()
                unique, di = np.unique(days, return_inverse=True)
                nd = len(unique)
                rng = np.random.default_rng(20261107)
                draws = np.vstack((np.ones(nd), rng.multinomial(nd, np.full(nd, 1/nd), size=1000)))
                for role in ROLES:
                    base = z[role+'_base'].astype('i8')
                    with np.load(D/'errors/hangouts53/data'/f'{pop}_{seed}.npz', allow_pickle=False) as saved:
                        np.testing.assert_array_equal(saved['id'], meta['id'])
                        np.testing.assert_array_equal(base, saved[REFERENCE[role]].argmax(1))
                    base_day = cm_by_day(y, base, di, nd, w)
                    base_dist = series(base_day, draws)
                    base_quality = {k: v[0] for k, v in base_dist.items()}
                    role_key = dict(population=pop, seed=seed, role=role)
                    for scope in SCOPES:
                        placement.extend(dict(**role_key, scope=scope, **r) for r in error_placement(y, base, w, regions, scope))
                    trials = [('none','baseline','none')] + [(sc, md, gu) for sc in SCOPES for md in MODES for gu in GUARDS]
                    for scope, mode, guard in trials:
                        if mode == 'baseline':
                            pred, calls = base, np.zeros(len(y), dtype=bool)
                        else:
                            pred = z['__'.join((role, scope, mode, guard))].astype('i8')
                            calls = region_mask(regions, scope)[base]
                        assert pred.shape == y.shape and np.all((pred >= 0) & (pred < C))
                        np.testing.assert_array_equal(pred[~calls], base[~calls])
                        np.testing.assert_array_equal(regions[pred], regions[base])
                        hchange = int(np.sum((pred == H) != (base == H)))
                        if guard == 'guard':
                            assert hchange == 0
                        day_cm = base_day if mode == 'baseline' else cm_by_day(y, pred, di, nd, w)
                        cm = day_cm.sum(0).reshape(C, C)
                        raw = np.bincount(C*y+pred, minlength=C*C).reshape(C, C)
                        current = {m: float(v[0]) for m, v in score(cm[None]).items()}
                        key = dict(**role_key, scope=scope, mode=mode, guard=guard)
                        harmful, corrected = (base == y) & (pred != y), (base != y) & (pred == y)
                        assert raw.trace() == int((base == y).sum()) + corrected.sum() - harmful.sum()
                        assert np.isclose(cm.trace(), w[base == y].sum() + w[corrected].sum() - w[harmful].sum())
                        minimal = calls & (base != H) if guard == 'guard' else calls
                        scores.append(dict(**key, n=len(y), mass=w.sum(), **{m:current[m] for m in METRICS},
                            **{'delta_'+m:current[m]-base_quality[m] for m in METRICS},
                            corrected=int(corrected.sum()), harmed=int(harmful.sum()), changed=int((pred != base).sum()),
                            weighted_corrected=w[corrected].sum(), weighted_harmed=w[harmful].sum(),
                            weighted_changed=w[pred != base].sum(), calls=int(calls.sum()), call_pct=100*calls.mean(),
                            weighted_call_pct=100*w[calls].sum()/w.sum(), minimal_calls=int(minimal.sum()),
                            minimal_weighted_call_pct=100*w[minimal].sum()/w.sum(), H_changed=hchange,
                            H_actual=int(raw[H].sum()), H_predicted=int(raw[:,H].sum()), H_tp=int(raw[H,H]),
                            H_fp=int(raw[:,H].sum()-raw[H,H])))
                        append_service(services, key, cm, raw, labels)
                        if guard == 'guard':
                            dist = series(day_cm, draws)
                            delta = {m: dist[m] - base_dist[m] for m in METRICS}
                            add_ci(intervals, key, delta)
                            delta_by_seeds[(role,scope,mode,guard)].append(delta)
        for (role,scope,mode,guard), pair in delta_by_seeds.items():
            assert len(pair) == len(SEEDS)
            average = {m: np.mean([x[m] for x in pair], axis=0) for m in METRICS}
            add_ci(intervals, dict(population=pop, seed='mean', role=role, scope=scope, mode=mode, guard=guard), average)
    gates = selection(scores)
    gate_file = HERE / 'gates.json'
    gate_record = dict(development_files={k:v for k,v in fingerprints.items() if k.startswith('val')},
                       protocol=digest(HERE/'PLAN.md'), choice=gates)
    if stage == 'development':
        if gate_file.exists():
            assert json.loads(gate_file.read_text()) == gate_record
        else:
            gate_file.write_text(json.dumps(gate_record, indent=2, ensure_ascii=False)+'\n')
    else:
        assert json.loads(gate_file.read_text()) == gate_record
    prefix = 'dev_' if stage == 'development' else ''
    for filename, rows in [('metrics.csv',scores), ('services.csv',services), ('error_placement.csv',placement), ('intervals.csv',intervals)]:
        csvwrite(prefix+filename, rows)
    print(stage, len(scores), 'rows', len(services), 'service rows', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--development-only', action='store_true')
    mode.add_argument('--all', action='store_true')
    args = parser.parse_args()
    evaluate(DEVELOPMENT if args.development_only else DEVELOPMENT+EVALUATION,
             'development' if args.development_only else 'all')
