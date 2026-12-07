"""AD cached-TRAIN provenance and observed-DEV equality audit; no model execution."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import argparse
import hashlib
import inspect
import json
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DESIGN_SHA = '22310fd86919dadde09e5174319ffc1da0bd2d6cbf2164fc2e77fec02a15cde6'
U = 'experiments/2026-10-04_matched_instagram_support'
S = 'experiments/2026-10-04_native_known_coverage'
I = 'experiments/2026-10-04_frozen_feature_fit'
L = 'experiments/2026-10-04_full_source_head'
G = 'experiments/2026-10-04_native_diversity'
AB = 'experiments/2026-10-04_fresh_session_replication'
AC = 'experiments/2026-10-04_client_profile_shift'
read = lambda path: json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def arrsha(a, dtype):
    return hashlib.sha256(np.ascontiguousarray(a, dtype=dtype).tobytes()).hexdigest()


def jsonsha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def prepare():
    design_path = HERE / 'design.draft.json'
    assert sha(design_path) == DESIGN_SHA
    design = read(design_path)
    expected = dict(design['sources_sha256'])
    accessed = {str(design_path.relative_to(ROOT)): DESIGN_SHA}

    def pin(path, digest=None):
        path = Path(path)
        path = path if path.is_absolute() else ROOT / path
        key = str(path.relative_to(ROOT))
        assert 'reserved' not in key.lower(), 'Reserved artifacts are not needed by this audit'
        actual = sha(path)
        wanted = digest if digest is not None else expected.get(key)
        assert wanted is not None and actual == wanted, (key, actual, wanted)
        accessed[key] = actual
        return path

    def plan(path, digest=None):
        value = read(pin(path, digest))
        for key, value_sha in value.get('sources_sha256', {}).items():
            expected.setdefault(key, value_sha)
        return value

    up = plan(U + '/training_plan.json')
    sp = plan(up['paths']['S_plan'])
    ip = plan(sp['paths']['I_plan'])
    lp = plan(sp['paths']['L_plan'])
    ureadout = read(pin(U + '/readout.json'))
    ep = plan(U + '/evaluation_plan.json', ureadout['evaluation_plan_sha256'])
    protocol = read(pin(ip['paths']['protocol']))
    sys.path.insert(0, str(ROOT / 'experiments/2026-10-03_domain_adaptation'))
    import train_pilot as base
    for module in [base, base.r, base.r.runner, base.r.runner.legacy]:
        pin(Path(module.__file__))
    for function in [base.mixture, base.r.cropped]:
        pin(Path(inspect.getsourcefile(function)))
    base.r.runner.legacy.CLASSES = protocol['class_order']

    # Small frozen native banks provide direct row identities, not feature fingerprints.
    native = {}
    reused = []
    for manifest_path, input_path, manifest_digest, input_digest in [
        (ip['paths']['native_pool_manifest'], ip['paths']['native_pool'], None, None),
        (sp['paths']['train_manifest'], sp['paths']['train_inputs'], None, None),
        (up['paths']['train_manifest'], up['paths']['train_inputs'], None, None)]:
        manifest = read(pin(manifest_path, manifest_digest))
        with np.load(pin(input_path, input_digest), allow_pickle=False) as z:
            raw, labels = z['X'], z['y']
        assert raw.dtype == np.int32 and raw.shape == (len(manifest['rows']), 3, 30)
        assert np.array_equal(labels, [row['y'] for row in manifest['rows']])
        for j, row in enumerate(manifest['rows']):
            assert row['split'] == 'train' and row['id'] not in native
            native[row['id']] = (raw[j], row, input_path, j)
    assert len(native) == 70
    for path in [G + '/development_readiness.json', S + '/admission.json', U + '/admission.json',
                 AB + '/admission.json', AC + '/admission.json', AC + '/novelty_registry.json']:
        data = read(pin(path))
        for key, digest in data.get('sources_sha256', data.get('source_sha256', {})).items():
            expected.setdefault(key, digest)
        reused.append({'path': path, 'sha256': accessed[path], 'status': data['status'],
                       'use': 'Existing provenance only; exact selected-bank comparisons are recomputed below'})

    # Preserve existing cohort ordering and denominators, adding only input fingerprints.
    dev_entries = {name: {k: v for k, v in entry.items() if k != 'S_cache_records'}
                   for name, entry in ep['cohorts'].items()}
    for name, home in [('AB_fresh', AB), ('AC_profile', AC)]:
        admission = read(pin(home + '/admission.json'))
        rows = admission['rows']
        dev_entries[name] = dict(input_path=admission['inputs_path'], input_sha256=admission['inputs_sha256'],
            indices=list(range(len(rows))), ids=[r['id'] for r in rows], labels=[r['y'] for r in rows],
            n=len(rows), raw500_array_sha256=admission['raw500_array_sha256'], batch=1,
            admission_path=home + '/admission.json', admission_sha256=accessed[home + '/admission.json'])
    dev_data = {}
    for name, entry in dev_entries.items():
        source = name in ['202505', 'QUIC22_Week47']
        with np.load(pin(entry['input_path'], entry['input_sha256']), allow_pickle=False) as z:
            index = np.asarray(entry['indices'], dtype=np.int64)
            raw = z['X'][index]
            labels = z['y'][index]
            source_ids = z['id'][index].tolist() if source else None
        if source:
            raw = base.r.cropped(raw, 500)
            namespace = 'CESNET-QUIC22' if name == 'QUIC22_Week47' else 'CESNET-QUICEXT-25'
            identities = [namespace + '|' + str(v).split(':')[-1] for v in source_ids]
            assert entry['ids'] == [name + '/' + str(v) for v in source_ids]
            sessions = []
        else:
            manifest_path = str(Path(entry['input_path']).with_name('input_manifest.json'))
            if name in ['AB_fresh', 'AC_profile']:
                manifest_digest = read(ROOT / entry['admission_path']).get('input_manifest_sha256')
                if manifest_digest is None:
                    # The admission pins the NPZ and its complete ordered rows; compare manifest rows exactly.
                    manifest_digest = sha(ROOT / manifest_path)
            else:
                manifest_digest = None
            manifest = read(pin(manifest_path, manifest_digest))
            metadata = [manifest['rows'][int(i)] for i in index]
            assert [r['id'] for r in metadata] == entry['ids']
            assert [r['y'] for r in metadata] == entry['labels']
            if name in ['AB_fresh', 'AC_profile']:
                assert metadata == read(ROOT / entry['admission_path'])['rows']
            assert all(r['split'] == 'development' for r in metadata)
            sessions = [r.get('capture_id', r.get('capture_session_id')) for r in metadata]
            assert all(sessions)
            identities = ['native_capture|' + v for v in entry['ids']]
            entry.update(manifest_path=manifest_path, manifest_sha256=accessed[manifest_path])
        assert raw.dtype == np.int32 and raw.shape == (entry['n'], 3, 30)
        assert np.array_equal(labels, entry['labels'])
        assert arrsha(raw, '<i4') == entry['raw500_array_sha256']
        normalized = base.r.runner.clip(raw)
        entry.update(input_transform='crop500' if source else 'already_raw500',
            normalized_array_sha256=arrsha(normalized, '<f4'), ordered_ids_sha256=jsonsha(entry['ids']),
            labels_sha256=arrsha(labels, '<i8'), capture_session_ids=sessions,
            namespace_identities=identities, raw500_row_sha256=[arrsha(x, '<i4') for x in raw],
            normalized_row_sha256=[arrsha(x, '<f4') for x in normalized])
        dev_data[name] = entry
    assert {k: v['n'] for k, v in dev_data.items()} == {
        'native': 15, 'new_native': 17, 'fresh_native': 48, '202505': 512, 'QUIC22_Week47': 512,
        'O_cloud': 46, 'R_known': 24, 'AB_fresh': 45, 'AC_profile': 21}

    original = read(pin(ip['paths']['original_design']))
    oe_path = original['source_outside']['path']
    with np.load(pin(oe_path), allow_pickle=False) as z:
        oe_raw, oe_y, oe_ids = z['X'], z['y'], z['id']
    eligible = np.flatnonzero(oe_y < 0)
    oe500 = base.r.cropped(oe_raw[eligible], 500)
    assert len(eligible) == 10000 and arrsha(oe500, '<i4') == original['source_outside']['raw500_X_sha256']
    training, overlap = {}, {}
    for seed in ['42', '43', '44']:
        specification = design['training_data']['per_seed'][seed]
        cache = specification['cache_paths']
        paths = {key: pin(value) for key, value in cache.items()}
        receipt, manifest, summary = read(paths['feature_receipt']), read(paths['manifest']), read(paths['summary'])
        rows = manifest['rows']
        with np.load(paths['features'], allow_pickle=False) as z:
            features, labels, weights, groups = (z[key] for key in ['features', 'y', 'multiplicity', 'group'])
        assert features.dtype == np.float32 and list(features.shape) == specification['shape']
        assert labels.dtype == groups.dtype == np.int64 and weights.dtype == np.float64
        assert np.isfinite(features).all() and np.isfinite(weights).all() and (weights > 0).all()
        assert len(rows) == len(features) and len({r['id'] for r in rows}) == len(rows)
        for array, key, dtype in [(features, 'feature_array_sha256', '<f4'), (labels, 'labels_sha256', '<i8'),
                                 (weights, 'multiplicity_float64_sha256', '<f8'), (groups, 'group_sha256', '<i8')]:
            assert arrsha(array, dtype) == receipt[key]
        assert receipt['feature_file_sha256'] == accessed[cache['features']] == summary['identity']['feature_file_sha256']
        assert receipt['input_manifest_sha256'] == accessed[cache['manifest']] == summary['identity']['input_manifest_sha256']
        assert summary['identity']['feature_receipt_sha256'] == accessed[cache['feature_receipt']]
        assert summary['identity']['plan_sha256'] == accessed[U + '/training_plan.json']
        assert receipt['extractor_state_sha256'] == specification['extractor_state_sha256'] and receipt['extractor_state_unchanged']
        assert receipt['A_checkpoint_sha256'] == specification['original_A_checkpoint']['checkpoint_sha256']
        assert np.array_equal(labels, [r['y'] for r in rows]) and np.array_equal(groups, [r['group'] for r in rows])
        assert np.array_equal(weights, [r['multiplicity'] for r in rows]) and all(r['split'] == 'train' for r in rows)
        assert np.array_equal(labels >= 0, np.isin(groups, [0, 1]))
        assert manifest['U_train_admission_sha256'] == accessed[U + '/admission.json']
        assert receipt['existing_S_features_labels_and_order_exact'] and receipt['unchanged_non_instagram_row_weights']
        assert receipt['service_mode_weight_conservation']['all_preserved']
        sentry = up['per_seed'][seed]
        pin(sentry['S_features'], receipt['S_feature_file_sha256'])
        pin(sentry['S_manifest'], receipt['S_input_manifest_sha256'])
        sreceipt = read(pin(sentry['S_feature_receipt']))
        assert sreceipt['extractor_state_sha256'] == receipt['extractor_state_sha256']
        for expert in [specification['original_A_checkpoint'], specification['fixed_experts']['B']]:
            pin(expert['checkpoint_path'], expert['checkpoint_sha256'])
        expert_u = specification['fixed_experts']['U']
        pin(expert_u['terminal_head_path'], expert_u['terminal_head_sha256'])

        # Recreate only actual source TRAIN inputs; never call source_data() (which opens validation).
        ientry = ip['per_seed'][seed]
        with np.load(pin(ientry['source_raw_path']), allow_pickle=False) as z:
            source = {key: z[key] for key in z.files}
        mixed, mask = base.mixture(source, budget=5000)
        source500 = base.r.cropped(mixed['X'], 500)
        lr = read(pin(L + f'/runs/seed{seed}/feature_receipt.json', lp['sources_sha256'].get(L + f'/runs/seed{seed}/feature_receipt.json')
                      or sp['sources_sha256'][L + f'/runs/seed{seed}/feature_receipt.json']))
        assert int(mask.sum()) == 25000 and source500.shape == (100000, 3, 30)
        assert arrsha(source500, '<i4') == lr['input_receipt']['source_raw500_sha256']
        assert arrsha(base.r.runner.clip(source500), '<f4') == lr['input_receipt']['normalized_full_known_input_sha256']
        raw = np.empty((len(rows), 3, 30), dtype=np.int32)
        identities, sessions, native_rows = [], [], []
        for j, row in enumerate(rows):
            group = row['group']
            if group in [0, 2]:
                file_index = row['source_file_row']
                ids, yy = (source['id'], source['y']) if group == 0 else (oe_ids, oe_y)
                assert row['source_id'] == int(ids[file_index]) and labels[j] == yy[file_index]
                assert row['source_path'] == (ientry['source_raw_path'] if group == 0 else oe_path)
                assert file_index == (row['input_index'] if group == 0 else int(eligible[row['input_index']]))
                raw[j] = source500[row['input_index']] if group == 0 else oe500[row['input_index']]
                identities.append('CESNET-QUICEXT-25|' + str(row['source_id']))
            else:
                raw[j], metadata, native_path, native_index = native[row['native_id']]
                assert labels[j] == metadata['y'] and row['capture_id'] == metadata['capture_id']
                identities.append('native_capture|' + row['native_id'])
                sessions.append(row['capture_id'])
                native_rows.append(dict(cache_index=j, id=row['id'], native_id=row['native_id'],
                    capture_id=row['capture_id'], group=group, y=int(labels[j]), service=row['service'],
                    original_multiplicity=float(weights[j]), input_path=native_path, input_index=native_index))
        normalized = base.r.runner.clip(raw)
        hashes = {'raw500': [arrsha(x, '<i4') for x in raw], 'normalized': [arrsha(x, '<f4') for x in normalized]}
        q = np.empty(len(rows), dtype=np.float64)
        roles = {}
        for group, expected_role in enumerate(specification['roles'].values()):
            ix = np.flatnonzero(groups == group)
            assert len(ix) == expected_role['rows'] and np.isclose(weights[ix].sum(), expected_role['multiplicity_sum'], atol=1e-10)
            q[ix] = .25 * weights[ix] / weights[ix].sum()
            roles[str(group)] = dict(rows=len(ix), multiplicity_sum=float(weights[ix].sum()), selector_weight_sum=float(q[ix].sum()))
        assert len(native_rows) == 70 and len(set(sessions)) == 68 and np.isclose(q.sum(), 1)
        session_weights = defaultdict(float)
        for row in native_rows:
            row['selector_weight'] = float(q[row['cache_index']])
            session_weights[row['capture_id']] += row['selector_weight']
        training[seed] = dict(cache_paths=cache, shape=list(features.shape), roles=roles,
            extractor_state_sha256=receipt['extractor_state_sha256'], ordered_rows_reference=dict(
                path=cache['manifest'], sha256=accessed[cache['manifest']], location='rows', count=len(rows)),
            ordered_provenance_ids_sha256=jsonsha(identities), labels_sha256=arrsha(labels, '<i8'),
            group_sha256=arrsha(groups, '<i8'), multiplicity_float64_sha256=arrsha(weights, '<f8'),
            selector_weights_sha256=arrsha(q, '<f8'), selected_raw500_array_sha256=arrsha(raw, '<i4'),
            selected_normalized_array_sha256=arrsha(normalized, '<f4'), native_rows=native_rows,
            native_capture_session_weights=dict(session_weights), native_rows_count=70, native_capture_sessions=68,
            feature_file_sha256=receipt['feature_file_sha256'], feature_array_sha256=receipt['feature_array_sha256'],
            verified=True)
        lookup = {}
        for kind, values in [('identity', identities), *hashes.items()]:
            mapping = defaultdict(list)
            for j, value in enumerate(values):
                mapping[value].append(j)
            lookup[kind] = mapping
        overlap[seed] = {}
        for name, dev in dev_data.items():
            result = {'capture_session': sorted(set(sessions).intersection(dev['capture_session_ids']))}
            for kind, values in [('identity', dev['namespace_identities']), ('raw500', dev['raw500_row_sha256']),
                                 ('normalized', dev['normalized_row_sha256'])]:
                result[kind] = [dict(development_index=j, development_id=dev['ids'][j], fingerprint=value,
                    training_indices=lookup[kind][value], training_ids=[rows[i]['id'] for i in lookup[kind][value]])
                    for j, value in enumerate(values) if value in lookup[kind]]
            result['comparison_complete'] = True
            result['disjoint'] = not any(result[k] for k in ['identity', 'capture_session', 'raw500', 'normalized'])
            overlap[seed][name] = result
        del features, normalized, raw, source, mixed, source500
    development_ready = all(v['disjoint'] for cohorts in overlap.values() for v in cohorts.values())
    result = dict(status='TRAIN_cache_and_observed_development_readiness_complete',
        completed_utc=datetime.now(timezone.utc).isoformat(), design_sha256=DESIGN_SHA,
        preparation_script_sha256=sha(__file__), training_ready=True, development_ready=development_ready,
        training_by_seed=training, development_inputs_by_cohort=dev_data, overlap_summary=overlap,
        selected_training_sources_sha256={p: accessed[p] for seed in design['training_data']['per_seed'].values()
                                         for p in seed['cache_paths'].values()},
        sources_sha256=accessed, reused_readiness_receipts=reused, reused_readiness_receipt_count=len(reused),
        compared_development_cohorts=len(dev_data), observed_rows_per_seed=sum(v['n'] for v in dev_data.values()),
        reserved_inputs_opened=False, reserved_labels_opened=False, model_loaded=False, new_model_forwards=0,
        new_fits=0, new_captures=0, source_raw_reconstruction='Exact registered mixture500 and frozen official clip; no source_data() call',
        overlap_policy='No rows dropped. Any overlap is evidence for explicit parent interpretation, not automatically accepted holdout.',
        limitations=['Exact identity/raw500/normalized equality only; no near-duplicate or independent-session guarantee.',
                    'All nine cohorts were already observed; this audit does not make them final tests.',
                    '448D feature fingerprints were never used to establish input disjointness.'])
    (HERE / 'readiness.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(dict(status=result['status'], training_ready=True, development_ready=development_ready,
        cohorts=len(dev_data), rows_per_seed=result['observed_rows_per_seed'],
        overlap_counts={seed: {name: {k: len(v[k]) for k in ['identity', 'capture_session', 'raw500', 'normalized']}
                              for name, v in cohorts.items() if not v['disjoint']} for seed, cohorts in overlap.items()})))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare', action='store_true', required=True)
    parser.parse_args()
    prepare()
