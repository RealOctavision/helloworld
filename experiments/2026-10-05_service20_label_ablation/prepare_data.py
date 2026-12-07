"""Service census and common-ID 5/30 packet temporal cohorts."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = HERE / 'data'
SOURCE = ROOT / 'research/2026-09-22_plan_support/data/CESNET-QUICEXT-25-XS.h5'
SOURCE_SHA = '6b323c4c53b7c9d0ec9011f895b3c5ba6b35247576e41ef19fe84ab8632810ab'
sys.path.insert(0, str(ROOT))


def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def write_json(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    temp.replace(path)


def subset(a, idx):
    return {k: v[idx] for k, v in a.items()}


def prefix_hashes(x):
    x = np.array(x[:, :, :5], dtype='<i4', copy=True)
    np.clip(x[:, 0], 0, 65000, out=x[:, 0])
    np.clip(x[:, 2], 1, 1500, out=x[:, 2])
    x.transpose(0, 2, 1)[x[:, 1] == 0] = 0
    return np.asarray([hashlib.sha256(row.tobytes()).hexdigest() for row in x], dtype='S64')


def unique_pairs(a):
    a = dict(a); a['hash'] = prefix_hashes(a['X'])
    first = {}
    for i, (h, y) in enumerate(zip(a['hash'], a['y'])):
        first.setdefault((h, int(y)), i)
    return subset(a, np.asarray(sorted(first.values()), dtype=np.int64))


def exclude_seen(a, seen):
    return subset(a, ~np.isin(a['hash'], seen))


def scan(month):
    import tables
    from pilot.prepare_data import quality
    parts = []; raw_counts = np.zeros(53, dtype=np.int64)
    with tables.open_file(SOURCE, mode='r') as source:
        for table in source.root.flows:
            if not table.name.startswith('D' + month):
                continue
            app = table.col('APP'); idx = np.flatnonzero((app >= 1) & (app <= 50))
            x = table.read_coordinates(idx, field='PPI')
            good, _ = quality(x)
            x = x[good].astype(np.int32)
            y = app[idx][good].astype(np.int64)
            raw_counts += np.bincount(y, minlength=53)
            parts.append(dict(X=x, y=y, id=table.read_coordinates(idx, field='ID')[good],
                              date=np.full(len(y), table.name[1:], dtype='U8')))
    a = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    if len(np.unique(a['id'])) != len(a['id']):
        raise ValueError('Repeated source IDs')
    result = unique_pairs(a)
    print(json.dumps(dict(month=month, quality=len(a['y']), prefix_pairs=len(result['y']))), flush=True)
    return result, raw_counts.tolist()


def load_pool(month):
    with np.load(DATA / f'pool_{month}.npz', allow_pickle=False) as a:
        return {k: a[k].copy() for k in a.files}


def census():
    DATA.mkdir(parents=True, exist_ok=True)
    manifest = DATA / 'census.json'
    if manifest.exists():
        m = json.loads(manifest.read_text())
        for name, sha in m['artifacts'].items():
            if digest(DATA / name) != sha:
                raise ValueError('Census artifact changed ' + name)
        print('Existing census verified', flush=True); return
    if digest(SOURCE) != SOURCE_SHA:
        raise ValueError('Source checksum changed')
    jan, raw_jan = scan('202501'); feb, raw_feb = scan('202502')
    feb_raw_hashes = np.unique(feb['hash'])
    feb = exclude_seen(feb, jan['hash'])
    artifacts = {}
    for month, a in [('202501', jan), ('202502', feb)]:
        name = f'pool_{month}.npz'; np.savez_compressed(DATA / name, **a)
        artifacts[name] = digest(DATA / name)
    name = 'all_development_prefix_hashes.npy'
    np.save(DATA / name, np.unique(np.concatenate([jan['hash'], feb_raw_hashes])), allow_pickle=False)
    artifacts[name] = digest(DATA / name)
    with (SOURCE.parent / 'servicemap.csv').open() as f:
        services = list(csv.DictReader(f))
    nj = np.bincount(jan['y'], minlength=53); nf = np.bincount(feb['y'], minlength=53)
    support = [dict(code=i, tag=s['Tag'], name=s['Service'], provider=s['Service Provider'],
                    january_raw=raw_jan[i], january=int(nj[i]), february_raw=raw_feb[i], february=int(nf[i]))
               for i, s in enumerate(services[:50], 1)]
    write_json(manifest, dict(source=str(SOURCE), source_sha256=SOURCE_SHA, artifacts=artifacts, support=support,
                             rule='Unique (clipped first-five-packet input, label) pairs; cross-label conflicts retained; February excludes every January input hash'))
    print(json.dumps(support), flush=True)


def save_split(path, a):
    np.savez_compressed(path, **a)
    return dict(sha256=digest(path), rows=len(a['y']), counts=np.bincount(a['y']).tolist())


def development():
    protocol = json.loads((HERE / 'protocol.json').read_text())
    path = DATA / 'manifest.json'
    if path.exists():
        manifest = json.loads(path.read_text())
        if manifest['protocol_sha256'] != digest(HERE / 'protocol.json'):
            raise ValueError('Protocol changed')
        for name, item in manifest['artifacts'].items():
            if digest(DATA / name) != item['sha256']:
                raise ValueError('Prepared split changed ' + name)
        print('Development splits verified', flush=True); return
    census()
    jan = load_pool('202501'); feb = load_pool('202502'); artifacts = {}
    for seed in protocol['seeds']:
        selections = {}
        for code in sorted({c for v in protocol['cohorts'].values() for c in v['codes']}):
            # Selection has no teacher dependency and is identical for shared services across tasks.
            rng = np.random.default_rng(np.random.SeedSequence([seed, code]))
            selections[code] = (rng.permutation(np.flatnonzero(jan['y'] == code))[:200],
                                rng.permutation(np.flatnonzero(feb['y'] == code))[:10])
        for name, cohort in protocol['cohorts'].items():
            for role, pool, item in [('train', jan, 0), ('validation', feb, 1)]:
                idx = np.concatenate([selections[c][item] for c in cohort['codes']])
                a = subset(pool, idx)
                a['y'] = np.asarray([cohort['codes'].index(int(c)) for c in a['y']], dtype=np.int64)
                a['manual'] = np.tile(np.arange(200) < 40, len(cohort['codes'])) if role == 'train' else np.ones(len(idx), dtype=bool)
                filename = f'{name}_seed{seed}_{role}.npz'
                artifacts[filename] = save_split(DATA / filename, a)
    write_json(path, dict(protocol_sha256=digest(HERE/'protocol.json'), census_sha256=digest(DATA/'census.json'),
                         artifacts=artifacts, shared_class_ids_identical=True, packet_ids_identical=True))
    print(json.dumps(dict(status='development_prepared', splits=len(artifacts))), flush=True)


def temporal_test():
    frozen = HERE / 'frozen_selection.json'
    if not frozen.exists():
        raise ValueError('Freeze all models before March readout')
    protocol = json.loads((HERE/'protocol.json').read_text())
    path = DATA/'test_manifest.json'
    if path.exists():
        m = json.loads(path.read_text())
        if m['frozen_sha256'] != digest(frozen):
            raise ValueError('Frozen model selection changed')
        for name, item in m['artifacts'].items():
            if digest(DATA/name) != item['sha256']:
                raise ValueError('Temporal split changed')
        return
    if digest(SOURCE) != SOURCE_SHA:
        raise ValueError('Source changed before March evaluation')
    census_manifest = json.loads((DATA/'census.json').read_text())
    exclusion_name = 'all_development_prefix_hashes.npy'
    if digest(DATA/exclusion_name) != census_manifest['artifacts'][exclusion_name]:
        raise ValueError('Development exclusion hashes changed')
    a, raw_counts = scan('202503')
    a = exclude_seen(a, np.load(DATA/'all_development_prefix_hashes.npy', allow_pickle=False))
    counts = np.bincount(a['y'], minlength=53)
    choices = {}
    for c in sorted({c for v in protocol['cohorts'].values() for c in v['codes']}):
        if counts[c] < 10:
            raise ValueError(f'March support for code {c} is only {counts[c]}; report unsupported classes instead of dropping them')
        rng = np.random.default_rng(np.random.SeedSequence([20261005, c]))
        choices[c] = rng.permutation(np.flatnonzero(a['y'] == c))[:200]
    artifacts = {}
    for name, cohort in protocol['cohorts'].items():
        idx = np.concatenate([choices[c] for c in cohort['codes']]); selected = subset(a, idx)
        selected['y'] = np.asarray([cohort['codes'].index(int(c)) for c in selected['y']], dtype=np.int64)
        selected['manual'] = np.ones(len(idx), dtype=bool)
        filename = f'{name}_test_march.npz'; artifacts[filename] = save_split(DATA/filename, selected)
    write_json(path, dict(frozen_sha256=digest(frozen), available_by_code=counts.tolist(),
                         raw_counts_by_code=raw_counts, artifacts=artifacts,
                         scope='Retrospective temporal benchmark, previously studied month; capped at 200 per class, all classes >=10'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('mode', choices=['census', 'development', 'test'], nargs='?', default='census')
    args = parser.parse_args()
    {'census':census, 'development':development, 'test':temporal_test}[args.mode]()
