"""Check native diversity training admission, modes and leakage; no inference.

Only existing old development and the four excluded preflight inputs are needed.
The future 48-session development cohort is deliberately not opened or required.
"""
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent/'2026-10-03_domain_adaptation'))
from train_pilot import ARRAY_SHA, leakage_check, r
import train_pilot

read = lambda p: json.loads(Path(p).read_text())
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    sources, checked, issues = {}, {}, []

    def track(path, expected=None):
        path = Path(path).resolve()
        relative = str(path.relative_to(ROOT))
        if relative not in checked:
            checked[relative] = sha(path)
        digest = checked[relative]
        if expected is not None and digest != expected:
            raise ValueError('Source hash mismatch: ' + relative)
        sources[relative] = digest
        return digest

    def require(condition, message):
        if not condition:
            raise ValueError(message)

    def load(folder, cohort):
        manifest_path, input_path = folder/'input_manifest.json', folder/'inputs.npz'
        d = read(manifest_path)
        track(manifest_path)
        track(input_path, d['inputs_sha256'])
        require(d['status'] == 'complete' and not d['inference_performed'] and d['new_fits'] == 0,
                'Input preparation must be complete without fitting/inference: ' + cohort)
        for path, digest in d['source_sha256'].items():
            track(ROOT/path, digest)
        with np.load(input_path, allow_pickle=False) as data:
            X, y = data['X'], data['y']
        require(X.dtype == np.int32 and X.shape == (len(d['rows']), 3, 30), 'Raw input contract: ' + cohort)
        require(y.dtype == np.int64 and y.shape == (len(X),) and np.array_equal(y, [row['y'] for row in d['rows']]),
                'Label/order contract: ' + cohort)
        normalized = r.runner.clip(X)
        require(normalized.dtype == np.float32 and normalized.shape == X.shape and np.isfinite(normalized).all(),
                'Frozen clip contract: ' + cohort)
        plans = [ROOT/p for p in d['source_sha256'] if p.endswith('/plan.json')]
        registered = {}
        for path in plans:
            for case in read(path).get('sessions', []):
                require(case['id'] not in registered or registered[case['id']] == case,
                        'Ambiguous registered session: ' + case['id'])
                registered[case['id']] = case
        rows = []
        for i, original in enumerate(d['rows']):
            row = dict(original, cohort=cohort, row_index=i)
            case = registered.get(row['capture_id'])
            require(case is not None, 'No registered session: ' + row['capture_id'])
            require(all(row[k] == case[k] for k in ['split', 'service', 'known', 'workload']),
                    'Input differs from registered session: ' + row['id'])
            require(case.get('mode') in ['fullpage', 'document_only'], 'Missing registered mode: ' + row['id'])
            row['mode'] = case['mode']
            require(row['capture_session_id'] == row['capture_id'] and row['known'] == (row['y'] >= 0),
                    'Invalid capture grouping or known flag: ' + row['id'])
            if row['known']:
                require(d['class_order'][row['y']] == row['service'], 'Known label differs: ' + row['id'])
            else:
                require(row['y'] == -1 and row['service'] not in d['class_order'], 'Invalid outside label: ' + row['id'])
            path = ROOT/row['source_npy']
            track(path, row['input_sha256'])
            require(np.array_equal(np.load(path, allow_pickle=False), X[i]), 'NPY/NPZ mismatch: ' + row['id'])
            n = int(np.count_nonzero(X[i, 1]))
            require(row['native_exporter_prefix_exact'] and 1 <= n <= 30 and row['prefix_packets'] == n,
                    'Native prefix evidence missing: ' + row['id'])
            require(np.isin(X[i, 1, :n], [-1, 1]).all() and np.all(X[i, :, n:] == 0)
                    and X[i, 0, 0] == 0 and np.all(X[i, 0] >= 0) and int(X[i, 0].sum()) <= 500
                    and np.all((X[i, 2, :n] > 0) & (X[i, 2, :n] <= 65535))
                    and 0 <= row['raw_wait_ms'] <= 500 and row['trigger'] in ['30_packets', '500ms'],
                    'Raw first30-or500ms contract failed: ' + row['id'])
            row.update(raw_sha256=ARRAY_SHA(X[i], '<i4'), normalized_sha256=ARRAY_SHA(normalized[i], '<f4'))
            rows.append(row)
        return dict(manifest=d, X=X, normalized=normalized, y=y, rows=rows)

    result = dict(status='failure', completed_utc=datetime.now(timezone.utc).isoformat(),
        new_inference=0, new_training=0, model_scores_read_for_admission=False,
        future_development_required=False, future_development_opened=False)
    try:
        for path in [Path(__file__), Path(train_pilot.__file__), Path(r.__file__), Path(r.runner.__file__),
                     Path(r.runner.legacy.__file__), HERE.parent/'2026-10-03_native_outside/check_inputs.py']:
            track(path)
        design_path = HERE/'design.json'
        design = read(design_path)
        track(design_path)
        train_plan_path = HERE/'train/plan.json'
        plan = read(train_plan_path)
        track(train_plan_path)
        track(ROOT/plan['design_path'], plan['design_sha256'])
        require(design['new_train_sessions'] == 28 and design['new_development_sessions'] == 48,
                'Unexpected registered design sizes')
        evidence = design['preflight_evidence']
        track(ROOT/evidence['path'], evidence['sha256'])
        require(evidence['admitted'] == 4 and evidence['model_inference'] is False, 'Unexpected preflight scope')
        groups = {
            'old_known': load(HERE.parent/'2026-10-03_domain_adaptation/admitted_data', 'old_known'),
            'old_outside': load(HERE.parent/'2026-10-03_native_outside/development', 'old_outside'),
            'new_train': load(HERE/'train', 'new_train'),
            'preflight': load((ROOT/evidence['path']).parent, 'preflight'),
        }
        classes = groups['old_known']['manifest']['class_order']
        require(all(g['manifest']['class_order'] == classes for g in groups.values()), 'Class order changed')
        new = groups['new_train']
        manifest = new['manifest']
        require(manifest['plan_sha256'] == sha(train_plan_path) and manifest['all_registered_sessions_captured']
                and manifest['capture_status'] == 'capture_complete', 'New capture cohort is incomplete')
        for key in ['capture_script_sha256', 'preparation_script_sha256']:
            require(plan[key] in manifest['source_sha256'].values(), 'Registered script provenance missing: ' + key)
        prior = groups['old_known']['rows'] + groups['old_outside']['rows']
        new_rows, preflight = new['rows'], groups['preflight']['rows']
        oldtrain = [x for x in prior if x['split'] == 'train']
        olddev = [x for x in prior if x['split'] == 'development']
        require(len(prior) == 62 and len(olddev) == 32 and len(oldtrain) == 30, 'Old partition sizes changed')
        require(sum(x['known'] for x in oldtrain) == 18 and sum(not x['known'] for x in oldtrain) == 12,
                'Original known18/outside12 training pool changed')
        require(len({x['capture_id'] for x in oldtrain if x['known']}) == 16
                and len({x['capture_id'] for x in oldtrain if not x['known']}) == 12, 'Original training session counts changed')
        require(len(preflight) == 4 and all(x['split'] == 'preflight' for x in preflight), 'Preflight four are not excluded')
        require(len(new_rows) == len(plan['sessions']) == 28 and all(x['role'] == 'main_document' and x['split'] == 'train' for x in new_rows)
                and len({x['capture_id'] for x in new_rows}) == 28, 'New train must have exactly28 main connections/sessions')
        require({x['capture_id'] for x in new_rows} == {x['id'] for x in plan['sessions']}, 'New session plan/admission mismatch')
        require(sum(x['known'] for x in new_rows) == 16 and sum(not x['known'] for x in new_rows) == 12,
                'New known16/outside12 counts changed')
        expected = Counter({(service, mode): 2 for service in design['train_known']['services'] + design['train_outside']['services']
                            for mode in design['modes']})
        require(Counter((x['service'], x['mode']) for x in new_rows) == expected, 'Missing/extra registered new train service×mode cell')
        require(not ({x['capture_id'] for x in new_rows} & {x['capture_id'] for x in prior + preflight}), 'New sessions reuse old/preflight identity')
        require(not ({x['source_npy'] for x in new_rows} & {x['source_npy'] for x in prior + preflight}), 'New inputs reuse an old/preflight file')
        train = oldtrain + new_rows
        require(all(x['service'] != 'bing' for x in train), 'Bing entered native training')
        all_rows = prior + new_rows + preflight
        require(len({x['id'] for x in all_rows}) == len(all_rows), 'Repeated input identity')
        raw = np.concatenate([g['X'] for g in groups.values()])
        normalized = np.concatenate([g['normalized'] for g in groups.values()])
        try:
            leakage = leakage_check(raw, normalized, all_rows)
        except ValueError as error:
            prefix = 'Train/nontrain leakage; no automatic dropping: '
            if not str(error).startswith(prefix):
                raise
            leakage = dict(collisions=json.loads(str(error)[len(prefix):]))
            issues.append('Exact training/nontraining collision; no automatic dropping')
        uniqueness, conflicts, duplicates = {}, {}, {}
        for field, name in [('raw_sha256', 'raw'), ('normalized_sha256', 'normalized')]:
            lookup = defaultdict(list)
            for row in train:
                lookup[row[field]].append(row)
            conflicts[name] = [dict(ids=[x['id'] for x in members], labels=[x['y'] for x in members], sha256=digest)
                for digest, members in lookup.items() if len({x['y'] for x in members}) > 1]
            duplicates[name] = [dict(ids=[x['id'] for x in members], labels=[x['y'] for x in members], sha256=digest)
                for digest, members in lookup.items() if len(members) > 1]
            uniqueness[name] = dict(training_rows=len(train), unique_training_inputs=len(lookup),
                new_training_rows=len(new_rows), unique_new_training_inputs=len({x[field] for x in new_rows}),
                old_development_rows=len(olddev), unique_old_development_inputs=len({x[field] for x in olddev}),
                excluded_preflight_rows=len(preflight), unique_preflight_inputs=len({x[field] for x in preflight}))
        if any(conflicts.values()):
            issues.append('Conflicting labels share an exact raw/clipped training input')
        mode_pools = []
        for service, mode in sorted({(x['service'], x['mode']) for x in train}):
            pool = [x for x in train if x['service'] == service and x['mode'] == mode]
            mode_pools.append(dict(service=service, mode=mode, known=pool[0]['known'], connections=len(pool),
                capture_sessions=len({x['capture_id'] for x in pool}),
                by_cohort=dict(Counter(x['cohort'] for x in pool)),
                capture_ids=sorted({x['capture_id'] for x in pool})))
        result.update(status='failure' if issues else 'ready_for_execution_registration',
            combined_counts=dict(training_known=sum(x['known'] for x in train), training_outside=sum(not x['known'] for x in train),
                training_connections=len(train), training_capture_sessions=len({x['capture_id'] for x in train}),
                old_development_known=sum(x['known'] for x in olddev), old_development_outside=sum(not x['known'] for x in olddev),
                excluded_preflight=len(preflight)),
            cohort_counts={name:dict(connections=len(g['rows']), capture_sessions=len({x['capture_id'] for x in g['rows']}),
                by_split=dict(Counter(x['split'] for x in g['rows']))) for name, g in groups.items()},
            training_mode_pools=mode_pools, native_split_check=leakage, uniqueness=uniqueness,
            contradictory_training_inputs=conflicts, duplicate_training_inputs=duplicates,
            rows=prior + new_rows, excluded_preflight_rows=preflight,
            sample_unit='Capture session; original video sessions may contribute multiple endpoint connections. Model seeds do not multiply data sample size.',
            limitations=['Old development32 remains evaluation-only; the future fresh48 cohort is not yet required or opened.',
                'All four new preflight inputs remain excluded; exact session/raw/clipped contamination makes this check fail.',
                'Raw microsecond first30-or500ms source preparation verified; official XS producer quantization parity remains unresolved.',
                'This checks native partitions and does not claim that original public training/calibration lacks repeated features.',
                'Endpoint categories and one local host/network do not establish whole-app or deployment-wide generalization.'])
    except (OSError, KeyError, IndexError, ValueError, AssertionError) as error:
        issues.append(type(error).__name__ + ': ' + str(error))
    result.update(issues=issues, source_sha256=dict(sorted(sources.items())))
    temporary = HERE/'data_readiness.tmp'
    temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(HERE/'data_readiness.json')
    print(json.dumps({k:v for k,v in result.items() if k not in ['rows', 'excluded_preflight_rows', 'source_sha256']}, ensure_ascii=False, indent=2))
    if result['status'] != 'ready_for_execution_registration':
        raise SystemExit('Readiness failed; inspect preserved data_readiness.json before any training.')


if __name__ == '__main__':
    main()
