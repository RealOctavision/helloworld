"""Posthoc label-aware A/U oracle bounds from saved observed predictions only."""
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXP = 'experiments/'
AUTO = EXP+'2026-10-01_autoloop/'
RUNTIME = AUTO+'current_runtime_results/'
U_PATH = EXP+'2026-10-04_matched_instagram_support/readout.json'
N_PATH = EXP+'2026-10-04_native_oe_confirmation/readout.json'
AB_PATH = EXP+'2026-10-04_fresh_session_replication/readout.json'
REFS = ['202505', 'QUIC22_Week47']


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def write(path, value):
    assert not path.exists(), f'Preserve existing result: {path}'
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False)+'\n')


def load_saved():
    sources = {}
    def pin(path):
        sources[path] = sha(ROOT/path)
        return ROOT/path
    def read(path):
        return json.loads(pin(path).read_text())
    u, n, ab = read(U_PATH), read(N_PATH), read(AB_PATH)
    protocol = read(EXP+'2026-10-03_input_contract/frozen_protocol.json')
    original_plan = read(RUNTIME+'deadline500_entropy_control/plan.json')
    cost = read(RUNTIME+'deadline_temporal_gate_cpu_cost/summary.json')['plan']
    for filename in ['run_deadline500_entropy_control.py', 'run_deadline_latency_budget.py']:
        assert sha(pin(AUTO+filename)) == original_plan['source_sha256'][filename]
    pin(AUTO+'benchmark_deadline_temporal_gate.py')
    pin(EXP+'2026-10-04_native_oe_confirmation/evaluate_confirmation.py')
    classes = protocol['class_order']
    cohorts, identities, missing = {}, {}, []
    for seed in ['42', '43', '44']:
        sd = u['seeds'][seed]
        policy = sd['operating_point']
        assert policy == protocol['seeds'][seed]['calibration'] == n['seeds'][seed]['operating_point'] == ab['seeds'][seed]['operating_point']
        folder = RUNTIME+f'deadline500_entropy_control/seed{seed}/'
        receipt = read(folder+'summary.json')
        assert receipt['checkpoint_sha256'] == protocol['seeds'][seed]['models']['original']['checkpoint_sha256']
        assert receipt['calibration']['temperature'] == policy['temperature']
        assert receipt['calibration']['thresholds']['entropy'] == policy['accept_threshold']
        cohorts[seed], identities[seed] = {}, {}
        for cohort in REFS:
            rows = sd['cohorts'][cohort]['rows']
            pool_path = RUNTIME+f'deadline_temporal_gate_cpu_cost/{cohort}_half_pool.npz'
            case = next(c for c in cost['cases'] if c['name'] == cohort+'_half')
            assert sha(pin(pool_path)) == case['pool_sha256'] == u['sources_sha256'][pool_path]
            with np.load(ROOT/pool_path, allow_pickle=False) as z:
                ids, y, indices = z['id'], z['y'], z['source_indices']
            assert len(rows) == len(ids) == 512
            assert [row['id'] for row in rows] == [cohort+'/'+str(i) for i in ids]
            assert [row['y'] for row in rows] == y.tolist()
            prediction_path = folder+cohort+'_predictions.npz'
            recorded = next(row for row in receipt['rows'] if row['cohort'] == cohort)
            assert sha(pin(prediction_path)) == recorded['predictions_sha256']
            # Index only the existing observed reference IDs; never select new rows.
            with np.load(ROOT/prediction_path, allow_pickle=False) as z:
                assert np.array_equal(z['id'][indices], ids)
                assert np.array_equal(z['y'][indices], y)
                pred, scores = z['pred'][indices], z['entropy'][indices]
            old = {row['id']: row for row in n['seeds'][seed]['cohorts'][cohort]['rows']}
            merged = []
            for i, row in enumerate(rows):
                assert row['y'] == old[row['id']]['y'] and row['models']['B'] == old[row['id']]['models']['B']
                accepted = bool(scores[i] >= policy['accept_threshold'])
                a = dict(argmax_index=int(pred[i]), prediction_index=int(pred[i]) if accepted else -1,
                         entropy_score=float(scores[i]), accepted=accepted)
                if seed == '42':
                    assert all(a[k] == old[row['id']]['models']['A'][k] for k in ['argmax_index', 'prediction_index', 'accepted'])
                merged.append(compact(row, dict(A=a, B=row['models']['B'], U=row['models']['U']), policy))
            cohorts[seed][cohort] = merged
            identities[seed][cohort] = dict(n=512, known=256, outside=256, row_identity_sha256=digest([(r['id'], r['y']) for r in merged]),
                input_pool_sha256=case['pool_sha256'], source_cohort_sha256=case['source_cohort_sha256'],
                selected_source_indices_sha256=digest(indices.tolist()), A_checkpoint_sha256=receipt['checkpoint_sha256'],
                A_cache_ID_label_and_original_policy_exact=True, U_B_cached_predictions_exact=True,
                input_contract='Same frozen raw pool; inclusive500ms crop then official clip, verified from pinned original and confirmation code.',
                runtime_caveat='A saved A100 FP32 scores; B/U saved CPU FP32 scores. No numerical rerun; seed42 A policy parity with prior CPU cache checked.')
        for cohort in ['native', 'new_native', 'fresh_native']:
            rows = sd['cohorts'][cohort]['rows']
            old = {row['id']: row for row in n['seeds'][seed]['cohorts'].get(cohort, {}).get('rows', [])}
            if not all(row['id'] in old and 'A' in old[row['id']]['models'] for row in rows):
                missing.append(dict(seed=int(seed), cohort=cohort, n=len(rows), reason='No complete saved A predictions in inspected caches; no new evaluation.'))
                continue
            merged = []
            for row in rows:
                prior = old[row['id']]
                assert row['split'] == 'development' and all(row[k] == prior[k] for k in ['id', 'y', 'input_sha256', 'capture_id'])
                assert row['models']['B'] == prior['models']['B']
                merged.append(compact(row, dict(A=prior['models']['A'], B=row['models']['B'], U=row['models']['U']), policy))
            cohorts[seed][cohort] = merged
        for cohort, rows in [('O_cloud', sd['cohorts']['O_cloud']['rows']), ('R_known', sd['cohorts']['R_known']['rows']), ('AB_fresh', ab['seeds'][seed]['rows'])]:
            assert all(row['split'] == 'development' for row in rows)
            cohorts[seed][cohort] = [compact(row, {a: row['models'][b] for a,b in [('A','A_original'),('B','B_source_continuation'),('U','U')]}, policy) for row in rows]
        for cohort, rows in cohorts[seed].items():
            assert len({row['id'] for row in rows}) == len(rows)
            identities[seed].setdefault(cohort, dict(n=len(rows), row_identity_sha256=digest([(r['id'],r['y'],r.get('input_sha256')) for r in rows]), same_saved_input_rows=True))
    return cohorts, identities, missing, sources


def compact(row, models, policy):
    result = {k: row[k] for k in ['id','y','service','split','capture_id','input_sha256','mode'] if k in row}
    result['models'] = {}
    for arm, model in models.items():
        accepted = model['prediction_index'] >= 0
        assert accepted == (model['entropy_score'] >= policy['accept_threshold']) == model['accepted']
        assert not accepted or model['prediction_index'] == model['argmax_index']
        result['models'][arm] = {k: model[k] for k in ['argmax_index','prediction_index','entropy_score','accepted']}
    return result


def counts(rows, arm):
    return dict(n=len(rows), known=sum(r['y']>=0 for r in rows), outside=sum(r['y']<0 for r in rows),
        raw_correct=sum(r['y']>=0 and r['models'][arm]['argmax_index']==r['y'] for r in rows),
        correct_accept=sum(r['y']>=0 and r['models'][arm]['prediction_index']==r['y'] for r in rows),
        known_wrong_accept=sum(r['y']>=0 and r['models'][arm]['prediction_index']>=0 and r['models'][arm]['prediction_index']!=r['y'] for r in rows),
        known_reject=sum(r['y']>=0 and r['models'][arm]['prediction_index']<0 for r in rows),
        outside_accept=sum(r['y']<0 and r['models'][arm]['prediction_index']>=0 for r in rows))


def analyze(rows, source):
    def rank(row, arm):
        m = row['models'][arm]
        if row['y']<0:return (not m['accepted'], arm=='U')
        return (m['prediction_index']==row['y'], m['argmax_index']==row['y'], not m['accepted'], arm=='U')
    chosen = []
    for row in rows:
        arm = max(['A','U'], key=lambda arm: rank(row,arm))
        row = dict(row, models=dict(row['models']), oracle_selected=arm)
        row['models']['oracle'] = row['models'][arm]
        row['models']['source_oracle_native_U'] = row['models'][arm if source else 'U']
        chosen.append(row)
    metrics = {arm:counts(chosen,arm) for arm in ['A','B','U','oracle','source_oracle_native_U']}
    o,b,u = (metrics[a] for a in ['oracle','B','U'])
    masks = {
        'known_both_raw_wrong': lambda r:r['y']>=0 and all(r['models'][a]['argmax_index']!=r['y'] for a in ['A','U']),
        'known_no_correct_accept_available': lambda r:r['y']>=0 and all(r['models'][a]['prediction_index']!=r['y'] for a in ['A','U']),
        'outside_both_accept_unavoidable': lambda r:r['y']<0 and all(r['models'][a]['accepted'] for a in ['A','U']),
        'B_correct_accept_unavailable_AU': lambda r:r['y']>=0 and r['models']['B']['prediction_index']==r['y'] and r['models']['oracle']['prediction_index']!=r['y'],
        'B_outside_reject_unavailable_AU': lambda r:r['y']<0 and not r['models']['B']['accepted'] and r['models']['oracle']['accepted'],
        'U_extra_outside_over_B_A_can_resolve': lambda r:r['y']<0 and r['models']['U']['accepted'] and not r['models']['B']['accepted'] and not r['models']['A']['accepted'],
        'U_extra_outside_over_B_A_cannot_resolve': lambda r:r['y']<0 and r['models']['U']['accepted'] and not r['models']['B']['accepted'] and r['models']['A']['accepted'],
    }
    details = {name:dict(count=len(selected), ids=[r['id'] for r in selected]) for name,f in masks.items() for selected in [[r for r in chosen if f(r)]]}
    retention = {arm:dict(raw_no_loss=metrics[arm]['raw_correct']>=u['raw_correct'], correct_accept_no_loss=metrics[arm]['correct_accept']>=u['correct_accept'],
        known_wrong_accept_no_increase=metrics[arm]['known_wrong_accept']<=u['known_wrong_accept'], outside_accept_no_increase=metrics[arm]['outside_accept']<=u['outside_accept'])
        for arm in ['oracle','source_oracle_native_U']}
    assert all(all(checks.values()) for checks in retention.values())
    return dict(counts=metrics, unavoidable_and_disagreements=details,
        B_source_guard_feasibility=dict(known_CA_strict_no_loss=o['correct_accept']>=b['correct_accept'],
            known_CA_existing_loss_le2=o['correct_accept']>=b['correct_accept']-2, outside_no_increase=o['outside_accept']<=b['outside_accept'],
            strict_both=o['correct_accept']>=b['correct_accept'] and o['outside_accept']<=b['outside_accept'],
            existing_both=o['correct_accept']>=b['correct_accept']-2 and o['outside_accept']<=b['outside_accept'],
            rowwise_B_successes_all_preservable=not details['B_correct_accept_unavailable_AU']['count'] and not details['B_outside_reject_unavailable_AU']['count']),
        U_retention=retention, CA_max_and_OA_min_simultaneous=True,
        oracle_rows=[dict(id=r['id'],y=r['y'],selected=r['oracle_selected'],predictions={a:r['models'][a]['prediction_index'] for a in ['A','B','U']}) for r in chosen])


def main(register):
    cohorts, identities, missing, sources = load_saved()
    sources[str(Path(__file__).relative_to(ROOT))] = sha(__file__)
    plan_path = HERE/'analysis_plan.json'
    if register:
        write(plan_path, dict(status='registered_before_oracle_counts', created_utc=datetime.now(timezone.utc).isoformat(),
            purpose='Posthoc descriptive A/U label-oracle selection feasibility versus saved B source guards; not a trained router.',
            sources_sha256=sources, row_identity=identities, unavailable=missing,
            scope='Only fixed existing source512+512 IDs and observed native development rows. No raw inputs, reserved rows, weights or new predictions.',
            method=dict(known='Choose lexicographically correct accepted class, correct raw argmax, rejection, U tie preference.',
                outside='Choose rejection whenever A or U rejects, prefer U on ties.',
                second_oracle='Use the same oracle on source, exactly U on native development; explicit domain-and-label oracle, not deployable routing.',
                simultaneous='Known and outside rows are disjoint; per-row free selection realizes max known CA and min outside accepts simultaneously.',
                guard='Report strict B known-CA no loss and original per-sourcecell loss<=2 separately; outside no increase in each cell. Rowwise B success preservation stricter than count guards.',
                retention='For each available native cohort/seed and service subgroup check U raw/CA no loss, wrong accept/OA no increase; U is an available oracle choice.',
                independence='Repeated seed predictions do not create new sessions; source groups each contain256known+256outside.'),
            outcome_counts_computed=False, new_model_forwards=0,new_fits=0,new_calibrations=0,new_captures=0,final_test_opened=False))
        print(json.dumps(dict(plan=str(plan_path.relative_to(ROOT)),sha256=sha(plan_path),unavailable=missing)))
        return
    plan=json.loads(plan_path.read_text());assert sources==plan['sources_sha256'] and identities==plan['row_identity'] and missing==plan['unavailable']
    results={seed:{name:analyze(rows,name in REFS) for name,rows in groups.items()} for seed,groups in cohorts.items()}
    for seed,groups in cohorts.items():
        for name,rows in groups.items():
            if name not in REFS:
                results[seed][name]['by_service']={service:analyze([r for r in rows if r['service']==service],False) for service in sorted({r['service'] for r in rows})}
    source_rows=[r for groups in cohorts.values() for name,rows in groups.items() if name in REFS for r in rows]
    aggregate=analyze(source_rows,True)
    aggregate.pop('oracle_rows')
    unique={name:len({r['id'] for groups in cohorts.values() for n,rows in groups.items() if n==name for r in rows}) for name in sorted({n for groups in cohorts.values() for n in groups})}
    out=dict(status='saved_AU_selection_oracle_feasibility_complete',completed_utc=datetime.now(timezone.utc).isoformat(),
        analysis_plan_sha256=sha(plan_path),sources_sha256=sources,row_identity=identities,seeds=results,aggregate_source=aggregate,
        all_source_cells_existing_guard_feasible=all(results[s][c]['B_source_guard_feasibility']['existing_both'] for s in results for c in REFS),
        unique_rows_by_cohort=unique,unavailable=missing,
        limitations=['Posthoc development explanation using true labels and free per-row selection; not router accuracy or evidence that inputs identify a good choice.',
            'Native retention is an oracle upper bound, partly tautological because U remains selectable. The second oracle assumes source/native identity is known.',
            'Count-level B feasibility does not imply preserving every B-correct or B-rejected row. Detailed unavailable IDs are retained.',
            'Same source and native rows repeated across seeds; aggregate seed-row totals are not independent samples.',
            'No complete A cache for several old native cohort/seed cells; no inference added to fill them.',
            'Original source A saved GPU scores and B/U CPU scores retained unchanged; identical policy/input/checkpoint provenance verified, no numerical rerun.'],
        new_model_forwards=0,new_fits=0,new_calibrations=0,new_captures=0,gate_tuning=False,policy_adopted=False,final_test_opened=False)
    assert all(sha(ROOT/p)==v for p,v in sources.items())
    write(HERE/'readout.json',out)
    print(json.dumps(dict(readout_sha256=sha(HERE/'readout.json'),all_source_cells_existing_guard_feasible=out['all_source_cells_existing_guard_feasible'],
        source_cells={s:{c:dict(counts=v['counts'],guards=v['B_source_guard_feasibility'],extra_A_can=v['unavoidable_and_disagreements']['U_extra_outside_over_B_A_can_resolve']['count'],extra_A_cannot=v['unavoidable_and_disagreements']['U_extra_outside_over_B_A_cannot_resolve']['count']) for c,v in groups.items() if c in REFS} for s,groups in results.items()},aggregate_counts=aggregate['counts']),indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser();mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--register',action='store_true');mode.add_argument('--run',action='store_true')
    main(parser.parse_args().register)
