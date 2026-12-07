"""Prepare larger, explicitly capped training pools; never fit a model.

Q1 is curated within each fixed label space before selecting January rows.
Existing January/April/May queries and February validation are excluded by
both source ID and exact canonical PPI across all three cohorts. This uses
held-out inputs for exclusion, never held-out labels for training curation.
"""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import shutil
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OLD = ROOT / 'experiments/2026-10-30_midterm_restart'
PREV = ROOT / 'experiments/2026-11-02_student_followup'
IMPROVE = ROOT / 'experiments/2026-11-01_student_improvements'
AUDIT = ROOT / 'experiments/2026-10-28_data_audit'
DIAG = ROOT / 'experiments/2026-11-01_flow_diagnosis'
sys.path.insert(0, str(OLD))
from data import canonical, exact_keys, contains, curate
sys.path.insert(0, str(PREV))
from prefix_stats import prefix_statistics

SEEDS = [301, 302]
MONTHS = ['202501', '202502', '202503']
STATS_COLUMNS = list(range(21, 26)) + list(range(35, 67))
COHORTS = ['google_only20', 'non_google13', 'google_included20']


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def dump(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def save(path, **values):
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('wb') as stream:
        np.savez_compressed(stream, **values)
    tmp.replace(path)


def per_class(y, n):
    return np.bincount(y, minlength=n).astype('int64').tolist()


def main():
    started = time.perf_counter()
    out = HERE / 'inputs'
    out.mkdir(parents=True, exist_ok=True)
    complete = out / 'index.json'
    if complete.exists():
        existing = json.loads(complete.read_text())
        for relative, expected in existing['artifact_sha256'].items():
            if sha(HERE / relative) != expected:
                raise RuntimeError(f'Existing prepared artifact changed: {relative}')
        print(json.dumps({'state': 'already_prepared', 'datasets': len(existing['datasets'])}))
        return
    cfg = json.loads((OLD / 'config.json').read_text())
    audit_manifest = json.loads((AUDIT / 'manifest.json').read_text())
    source_hashes = {}
    exclusion_files = sorted((IMPROVE / 'evaluation_inputs').glob('*.npz'))
    exclusion_files += [PREV / 'inputs' / f'{co}_validation.npz' for co in COHORTS]
    frozen_keys = np.empty(0, dtype='V360')
    frozen_ids = np.empty(0, dtype='u4')
    exclusions = []
    for path in exclusion_files:
        with np.load(path, allow_pickle=False) as data:
            frozen_keys = np.union1d(frozen_keys, exact_keys(data['X']))
            frozen_ids = np.union1d(frozen_ids, data['id'])
            exclusions.append({'path': str(path.relative_to(ROOT)), 'rows': len(data['id'])})
        source_hashes[str(path.relative_to(ROOT))] = sha(path)
    save(out / 'heldout_exclusions.npz', id=frozen_ids, canonical_keys=frozen_keys)
    print(json.dumps({'phase': 'frozen_exclusions', 'ids': len(frozen_ids), 'keys': len(frozen_keys)}), flush=True)

    meta = np.load(AUDIT / 'meta.npy', mmap_mode='r')[:audit_manifest['selected_valid_rows']]
    ppi = np.load(AUDIT / 'ppi.npy', mmap_mode='r')[:len(meta)]
    feature_meta = np.load(DIAG / 'meta.npy', mmap_mode='r')
    features = np.load(DIAG / 'features.npy', mmap_mode='r')
    feature_order = np.argsort(feature_meta['id'])
    feature_ids = feature_meta['id'][feature_order]
    month_codes = [audit_manifest['months'].index(m) for m in MONTHS]
    all_selections = {}
    datasets = {}
    cohort_audits = {}
    artifact_paths = [out / 'heldout_exclusions.npz']

    for co in COHORTS:
        config = cfg['cohorts'][co]
        classes, codes = config['classes'], config['codes']
        take = np.flatnonzero(np.isin(meta['month'], month_codes) & np.isin(meta['app'], codes))
        xm = canonical(ppi[take].transpose(0, 2, 1))
        ids = meta['id'][take]
        lookup = np.full(256, -1, dtype='i8')
        lookup[np.asarray(codes)] = np.arange(len(codes))
        ym = lookup[meta['app'][take]]
        keep, curation_rows, curation = curate(xm, ym, ids)
        curation_path = out / f'{co}_q1_curation.npz'
        save(curation_path, **curation_rows)
        artifact_paths.append(curation_path)
        del curation_rows
        x, y, ids = xm[keep], ym[keep], ids[keep]
        selected_meta = meta[take[keep]]
        months = np.asarray([int(audit_manifest['months'][int(m)]) for m in selected_meta['month']], dtype='i4')
        id_overlap = np.isin(ids, frozen_ids)
        ppi_overlap = contains(exact_keys(x), frozen_keys)
        allowed = ~(id_overlap | ppi_overlap)
        source_indices = take[keep][allowed]
        x, y, ids, months = x[allowed], y[allowed], ids[allowed], months[allowed]
        del xm, ym, take, keep, selected_meta
        january = months == 202501
        jan_counts = np.bincount(y[january], minlength=len(classes))
        q1_counts = np.bincount(y, minlength=len(classes))
        if np.any(jan_counts < 200):
            raise RuntimeError(f'{co}: insufficient January baseline support: {jan_counts}')
        specs = ([('google_jan200', 'jan', 200), ('google_jan1000', 'jan', 1000),
                  ('google_jan5000', 'jan', 5000), ('google_jan20000', 'jan', 20000),
                  ('google_q1matched5000', 'q1_matched_jan5000', 5000)] if co == 'google_only20'
                 else [('nongoogle_jan5000' if co == 'non_google13' else 'mixed_jan5000', 'jan', 5000)])
        selection_local = {}
        for seed in SEEDS:
            jan_rng, q1_rng = np.random.default_rng(seed), np.random.default_rng(seed + 100000)
            jan_perms = [jan_rng.permutation(np.flatnonzero(january & (y == label))) for label in range(len(classes))]
            q1_perms = [q1_rng.permutation(np.flatnonzero(y == label)) for label in range(len(classes))]
            for dataset_id, pool, cap in specs:
                target = np.minimum(jan_counts, cap)
                perms = jan_perms if pool == 'jan' else q1_perms
                chosen = np.concatenate([rows[:int(n)] for rows, n in zip(perms, target)]).astype('i8')
                if not np.array_equal(np.bincount(y[chosen], minlength=len(classes)), target):
                    raise RuntimeError(f'Selection support mismatch: {dataset_id}, seed {seed}')
                key = f'{dataset_id}_s{seed}'
                selection_local[key] = chosen
                if dataset_id not in datasets:
                    datasets[dataset_id] = dict(cohort=co, classes=classes, pool_path=f'inputs/{co}_pool.npz',
                        validation_path=f'inputs/{co}_validation.npz', selection_keys={}, seed_counts={},
                        nominal_cap=cap, sampling_pool=pool,
                        class_cap_policy='min(nominal_cap, available_January_class_rows)',
                        balanced=bool(np.all(target == target[0])), class_counts=dict(zip(classes, map(int, target))),
                        rows=int(target.sum()),
                        month_comparison_note='Q1 counterpart has exactly the Jan5000 per-class counts, but independently selected Q1 IDs.' if pool != 'jan' else 'January-only from the Q1-curated eligible pool.')
                ds = datasets[dataset_id]
                ds['selection_keys'][str(seed)] = key
                ds['seed_counts'][str(seed)] = dict(rows=len(chosen), month_counts={str(m): int(np.sum(months[chosen] == m)) for m in [202501, 202502, 202503]},
                    service_month_counts={name: {str(m): int(np.sum((y[chosen] == label) & (months[chosen] == m))) for m in [202501, 202502, 202503]} for label, name in enumerate(classes)})

        selected_union = np.unique(np.concatenate(list(selection_local.values())))
        selected_union = selected_union[np.argsort(ids[selected_union], kind='stable')]
        remap = np.full(len(x), -1, dtype='i8')
        remap[selected_union] = np.arange(len(selected_union))
        for key, chosen in selection_local.items():
            all_selections[key] = remap[chosen]
            if np.any(all_selections[key] < 0):
                raise RuntimeError('Invalid union remapping')
        xx, yy, ii, mm = x[selected_union], y[selected_union], ids[selected_union], months[selected_union]
        feature_pos = np.searchsorted(feature_ids, ii)
        if np.any(feature_pos >= len(feature_ids)) or not np.array_equal(feature_ids[feature_pos], ii):
            raise RuntimeError('Full-flow feature source ID missing')
        full_stats = np.asarray(features[feature_order[feature_pos]][:, STATS_COLUMNS], dtype='f4')
        full_stats[:, :3] = np.log1p(full_stats[:, :3])
        prefix_stats = np.concatenate([prefix_statistics(xx[i:i+10000]) for i in range(0, len(xx), 10000)])
        if not np.isfinite(full_stats).all() or not np.isfinite(prefix_stats).all():
            raise RuntimeError('Nonfinite statistics')
        pool_path = out / f'{co}_pool.npz'
        save(pool_path, X=xx, y=yy, id=ii, month=mm, prefix_stats37=prefix_stats, full_stats=full_stats,
             source_cache_row=source_indices[selected_union])
        artifact_paths.append(pool_path)
        val_src = PREV / 'inputs' / f'{co}_validation.npz'
        val_dst = out / f'{co}_validation.npz'
        shutil.copyfile(val_src, val_dst)
        assert sha(val_src) == sha(val_dst)
        artifact_paths.append(val_dst)
        remaining_id_overlap = int(np.isin(ii, frozen_ids).sum())
        remaining_ppi_overlap = int(contains(exact_keys(xx), frozen_keys).sum())
        if remaining_id_overlap or remaining_ppi_overlap:
            raise RuntimeError('Frozen holdout leaked into selected training pool')
        cohort_audits[co] = dict(classes=classes, q1_curation=curation,
            excluded_by_source_id=int(id_overlap.sum()), excluded_by_canonical_ppi=int(ppi_overlap.sum()),
            excluded_union=int((id_overlap | ppi_overlap).sum()),
            eligible_q1_rows=len(x), eligible_january_rows=int(january.sum()),
            q1_class_counts=dict(zip(classes, map(int, q1_counts))), january_class_counts=dict(zip(classes, map(int, jan_counts))),
            selected_union_rows=len(xx), selected_union_per_class=per_class(yy, len(classes)),
            remaining_heldout_id_overlap=remaining_id_overlap, remaining_heldout_ppi_overlap=remaining_ppi_overlap,
            january_caps_strictly_nested=True, validation_exact_copy_sha256=sha(val_dst))
        if co == 'google_only20':
            for seed in SEEDS:
                previous = set()
                for cap in [200, 1000, 5000, 20000]:
                    current = set(all_selections[f'google_jan{cap}_s{seed}'].tolist())
                    assert previous <= current
                    previous = current
                assert datasets['google_jan5000']['class_counts'] == datasets['google_q1matched5000']['class_counts']
        print(json.dumps({'cohort': co, 'union_rows': len(xx), 'january_minimum': int(jan_counts.min()), 'elapsed_seconds': time.perf_counter()-started}), flush=True)
        del x, y, ids, months, xx, yy, ii, mm, full_stats, prefix_stats, selection_local

    selections_path = out / 'selections.npz'
    save(selections_path, **all_selections)
    artifact_paths.append(selections_path)
    for path in [AUDIT/'manifest.json', AUDIT/'meta.npy', AUDIT/'ppi.npy', DIAG/'manifest.json', DIAG/'meta.npy', DIAG/'features.npy', OLD/'config.json', OLD/'data.py', PREV/'prefix_stats.py', Path(__file__)]:
        source_hashes[str(path.relative_to(ROOT))] = sha(path)
    audit = dict(created_utc=datetime.now(timezone.utc).isoformat(), seeds=SEEDS, training_months=MONTHS,
        source=cfg['source'], source_sha256_as_verified_by_original_audit=cfg['source_sha256'],
        equality='Exact canonical little-endian int32 [IPT,DIR,SIZE] x30; V360 equality, not rounded digest equality.',
        curation='Within each fixed cohort, curate Jan+Feb+Mar together: minimum source-ID representative per canonical PPI, quarantine all groups with conflicting training labels; then January restriction.',
        frozen_holdout_files=exclusions, frozen_holdout_ids=len(frozen_ids), frozen_holdout_canonical_keys=len(frozen_keys),
        holdout_label_usage='No held-out label used in curation or sampling. Held-out source IDs and canonical PPI are used only to exclude input overlap. This is input-aware, post-hoc separation, not an untouched test.',
        per_seed_nested_rule='One deterministic per-class January permutation; take first min(cap, available). Q1 matched uses independent seed+100000 permutations with January cap5000 counts.',
        source_sha256=source_hashes, cohorts=cohort_audits, datasets=datasets,
        source_array_order='X[N,3,30] channels IPT(ms),DIR,SIZE(B); month is integerYYYYMM; full_stats/prefix_stats37 require train-fitted standardization in runner.',
        full_stats_definition='Same 37 columns and first3 log1p as previous campaign; additional whole-flow observation. Prefix37 uses canonical first30 only.',
        data_preparation_only=True, model_fits=0, elapsed_seconds=time.perf_counter()-started)
    audit_path = out / 'data_audit.json'
    dump(audit_path, audit)
    artifact_paths.append(audit_path)
    index = dict(created_utc=audit['created_utc'], seeds=SEEDS, datasets=datasets,
        selections_path='inputs/selections.npz', audit_path='inputs/data_audit.json',
        cohorts={co: cfg['cohorts'][co] for co in COHORTS},
        artifact_sha256={str(p.relative_to(HERE)): sha(p) for p in artifact_paths}, source_sha256=source_hashes,
        constraints=['No training performed.', 'Nominal caps are not claimed as fully balanced budgets.', 'January evaluation is not used for training; same fixed holdouts retained.'])
    dump(complete, index)
    print(json.dumps({'state': 'prepared', 'datasets': {k: {'rows': v['rows'], 'balanced': v['balanced']} for k,v in datasets.items()}, 'elapsed_seconds': time.perf_counter()-started}), flush=True)


if __name__ == '__main__':
    main()
