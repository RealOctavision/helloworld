"""Exact overlap between five fixed 53-way panels and the documented specialist sources.
Runs before/independently of predictions. Never consults outcomes, APP labels, or routing.
"""
import csv
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
D = HERE.parents[1]
ROOT = D.parents[1]
HIST = ROOT / 'side_experiments/2026-11-05_temporal_robustness'
PREP = ROOT / 'experiments/2026-10-30_midterm_restart/data.py'
spec = importlib.util.spec_from_file_location('archived_ppi_format', PREP)
fmt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fmt)
POPS = ('val202409','val202411','xs_202504','xs_202505','fresh_s_may')
TAGS = ('google20','nongoogle13')


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def source_manifest():
    references = ROOT / 'side_experiments/2026-11-05_other_month_check/manifest.json'
    old = {r['path']:r['sha256'] for r in read(references)['references']}
    newer = HIST / 'data_manifest.json'
    hist = {str((HIST/p).relative_to(ROOT)):value for p,value in read(newer)['files'].items()}
    sources = []

    def add(path, tag, seed, role, selection=None):
        path = str(path)
        verification = old[path] if path in old else hist[path]
        sources.append(dict(path=path, tag=tag, seed=str(seed),role=role,
                            expected_sha=verification,selection=selection))

    for tag, seeds in [('google20',(401,402)),('nongoogle13',(301,302))]:
        folder = HIST.relative_to(ROOT) / tag
        for month in (202406,202408,202410):
            add(folder/f'history_{month}.npz',tag,'both','fit')
        for seed in seeds:
            add(folder/f'recent_{seed}.npz',tag,seed,'fit')
        for month in (202407,202411,202503):
            add(folder/f'val_{month}.npz',tag,'both','selection')

    goog = 'google20'
    e2 = Path('experiments/2026-11-05_autonomous_research/inputs')
    for seed in (401,402):
        add(e2/f'e2_march_s{seed}.npz',goog,seed,'fit')
    add(e2/'e2_validation_march_late.npz',goog,'both','selection')
    add('side_experiments/2026-11-05_sparse_weight_edits/structured/extra_labels/expanded/extra.npz',goog,'both','fit')
    add('side_experiments/2026-11-05_google20_round2/data/extra.npz',goog,'both','fit')
    add('side_experiments/2026-11-05_google_teacher_student/unlabelled/inputs.npz',goog,'both','distillation_pool')
    add('side_experiments/2026-11-05_google20_round2/data/history.npz',goog,'both','discarded_candidate')

    other = 'nongoogle13'
    mix = Path('side_experiments/2026-11-05_mixed_nongoogle_transfer/nongoogle13')
    prep = Path('experiments/2026-10-30_midterm_restart/prepared/non_google13')
    for seed in (301,302):
        add(mix/f'fit_{seed}.npz',other,seed,'fit')
        add(mix/f'old_fit_{seed}.npz',other,seed,'fit')
        add(prep/f'main_seed{seed-100}.npz',other,seed,'fit','rank < 200')
    add(mix/'validation.npz',other,'both','selection')
    add(prep/'validation.npz',other,'both','selection')
    add('experiments/2026-11-02_overnight_scaling/retry_20261102/inputs/non_google13_validation.npz',other,'both','selection')
    # Prior January evaluation is neither fit nor selection; don't treat previous observation as training.
    return sources


def main():
    rows = source_manifest()
    ids, keys, bounds, bindings = [],[],{},{}
    data_dir = D/'errors/hangouts53/data'
    trusted = read(data_dir/'manifest.json')['seeded']
    earlier = read(D/'secondary_route53/evaluation.json')['populations']
    for pop in POPS:
        f = data_dir/f'{pop}.npz'
        h = sha(f)
        assert h == (trusted[f.name] if pop.startswith('val') else earlier[pop]['data'])
        with np.load(f,allow_pickle=False) as z:
            population_ids = z['id'].astype('i8')
            assert len(np.unique(population_ids)) == len(population_ids)
            id_start = sum(map(len,ids))
            bounds[pop] = slice(id_start,id_start+len(population_ids))
            ids.append(population_ids)
            keys.append(fmt.exact_keys(fmt.canonical(z['X'])).copy())
        bindings[pop] = dict(data_sha=h,n=len(population_ids))
    ids = np.concatenate(ids)
    key, inverse = np.unique(np.concatenate(keys),return_inverse=True)
    del keys
    inverse = inverse.ravel()
    flags = {}
    detail = []
    for row in rows:
        path = ROOT/row['path']
        assert sha(path) == row['expected_sha']
        with np.load(path, allow_pickle=False) as z:
            ix = z['rank'] < 200 if row['selection']=='rank < 200' else slice(None)
            source_id = z['id'][ix].astype('i8')
            source_key = fmt.exact_keys(fmt.canonical(z['X'][ix]))
            if row['selection']=='rank < 200': assert len(source_id) == 2600
            iid = np.isin(ids, source_id)
            pp = fmt.contains(key,source_key)[inverse]
        row['source_rows_used'] = len(source_id)
        tag,role = row['tag'],row['role']
        seeds = {'google20':(401,402),'nongoogle13':(301,302)}[tag]
        for seed in seeds:
            if row['seed'] not in (str(seed),'both'):
                continue
            code = f'{tag}_{seed}_{role}'
            if code not in flags:
                flags[code] = np.zeros(len(ids),bool)
            flags[code] |= iid|pp
        for pop,b in bounds.items():
            detail.append(dict(pop=pop,tag=row['tag'],seed=row['seed'],role=row['role'],path=row['path'],
                               n=len(ids[b]),source_n=len(source_id),same_id=int(iid[b].sum()),
                               same_ppi=int(pp[b].sum()),same_id_or_ppi=int((iid[b]|pp[b]).sum())))
        print('checked',path.name,row['tag'],row['role'],flush=True)
    totals = []
    for pop,b in bounds.items():
        out = {flag:vector[b] for flag,vector in flags.items()}
        for tag in TAGS:
            for seed in ((401,402) if tag=='google20' else (301,302)):
                direct = [val for flag,val in flags.items() if flag.startswith(f'{tag}_{seed}_') and not flag.endswith('discarded_candidate')]
                out[f'{tag}_{seed}_known'] = np.logical_or.reduce(direct)[b]
        known = np.logical_or.reduce([value for flag,value in out.items() if flag.endswith('_known')])
        discarded = np.logical_or.reduce([value for flag,value in out.items() if flag.endswith('_discarded_candidate')])
        out['known_keep'] = ~known
        out['common_keep'] = ~(known|discarded)
        for tag in TAGS:
            for seed in ((401,402) if tag=='google20' else (301,302)):
                assert np.all(~out[f'{tag}_{seed}_known']|~out['common_keep'])
        assert np.all(~out['common_keep'] | out['known_keep'])
        for flag,val in out.items():
            totals.append(dict(pop=pop,n=len(val),indicator=flag,count=int(val.sum()),pct=100*val.mean()))
        output = HERE/f'{pop}_exposure.npz'
        np.savez_compressed(output,id=ids[b],**out)
        bindings[pop].update(mask_sha=sha(output),keep=int(out['common_keep'].sum()),
                             known_keep=int(out['known_keep'].sum()))
        with np.load(output) as c: np.testing.assert_array_equal(c['id'],ids[b])
        print('mask',pop,bindings[pop],flush=True)
    for fname,records in [('source_overlaps.csv',detail),('exposure_totals.csv',totals)]:
        with (HERE/fname).open('w',newline='') as fp:
            writer = csv.DictWriter(fp,fieldnames=records[0]);writer.writeheader();writer.writerows(records)
    meta = dict(sources=rows,panels=bindings,scope='known specialist selection and supervised fit, unlabelled distillation candidate pool, conservative extra discarded Q4 history in common_keep; no labels used; neither prior readouts nor public pretraining subjects can be made independent',script=sha(Path(__file__)),canonical_source=sha(PREP))
    (HERE/'exposure_manifest.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2)+'\n')


if __name__ == '__main__':
    main()
