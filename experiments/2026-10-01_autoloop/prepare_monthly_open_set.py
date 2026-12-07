"""Freeze April/May known/outside cohorts before evaluating eight existing models."""
import argparse
import json
from pathlib import Path
import zipfile
import numpy as np
import prepare_open_set as prior

HERE = Path(__file__).resolve().parent
MONTHS = [('202504', 20261015, 20261016), ('202505', 20261017, 20261018)]
KNOWN_SHA = {'202504':'c57b1f0a79db9c8891d4e5c275f25b78cfe64457174b6298096ee84a86a1c216',
             '202505':'e94350ac709b410b3bcee415d9ff28bb3f9ca59abab2ec7e5dc601cf674cc38c'}


def validate(data, month, codes):
    # Reuse the existing full data contract; substitute date only for its March assertion.
    assert np.char.startswith(data['date'], month).all()
    prior.validate(dict(data, date=np.full(len(data['id']), '20250301', dtype='U8')), codes)


def main():
    read = lambda p: json.loads(p.read_text())
    source_manifest = read(HERE/'data_manifest.json')
    assert source_manifest['source_sha256'] == prior.SOURCE_SHA
    assert source_manifest['source_sha256_verified_during_preparation']
    assert prior.SOURCE.stat().st_size == source_manifest['source_bytes']
    reference = read(HERE/'evaluation/open_set_manifest.json')
    codes, names = reference['codes'], reference['app_names']
    unknown_codes = sorted(set(map(int, names)) - set(codes))
    excluded = []
    for name, sha in source_manifest['artifacts'].items():
        path = HERE/'data'/name
        assert prior.pilot_prepare.sha256(path) == sha
        with np.load(path, allow_pickle=False) as a: excluded.append(a['id'])
    with np.load(HERE/'rejector_data/january_rejector_train.npz', allow_pickle=False) as a:
        excluded.append(a['id'])
    excluded = np.unique(np.concatenate(excluded))
    outputs = []
    for month, known_seed, unknown_seed in MONTHS:
        output = HERE/'evaluation'/f'open_set_{month}.npz'
        manifest_path = output.with_suffix('.json')
        if manifest_path.exists():
            manifest = read(manifest_path)
            assert manifest['prepare_sha256'] == prior.pilot_prepare.sha256(__file__)
            assert manifest['npz_sha256'] == prior.pilot_prepare.sha256(output)
        else:
            assert not output.exists(), 'Unmanifested cohort exists'
            known_path = HERE.parent/'2026-09-30_a100/prepared'/f'evaluation_{month}.npz'
            assert prior.pilot_prepare.sha256(known_path) == KNOWN_SHA[month]
            with np.load(known_path, allow_pickle=False) as a: known = dict(a)
            known['y'] = np.array([codes.index(int(code)) for code in known['app']], dtype=np.int64)
            unknown, quality = prior.runner.raw_month(prior.SOURCE, month, unknown_codes)
            unknown['y'] = np.full(len(unknown['id']), -1, dtype=np.int64)
            for data in [known, unknown]:
                data['app'] = data['app'].astype(np.int16)
                data['date'] = data['date'].astype('U8')
                validate(data, month, codes)
            source_counts = {label:{str(int(c)):int((data['app']==c).sum()) for c in np.unique(data['app'])}
                             for label,data in [('known',known),('outside',unknown)]}
            a = prior.sample(known, 100000, known_seed)
            b = prior.sample(unknown, 100000, unknown_seed)
            data = {key:np.concatenate([a[key], b[key]]) for key in a}
            validate(data, month, codes)
            assert not np.intersect1d(data['id'], excluded).size
            np.savez_compressed(output, **data)
            with np.load(output, allow_pickle=False) as saved:
                assert all(np.array_equal(saved[k],v) for k,v in data.items())
            manifest = dict(month=month, rows=len(data['id']), classes=reference['classes'], codes=codes,
                app_names=names, source_counts=source_counts, quality=quality,
                sampled_app_counts={str(int(c)):int((data['app']==c).sum()) for c in np.unique(data['app'])},
                known_rows=100000, outside_rows=100000, source_sha256=prior.SOURCE_SHA,
                known_source_sha256=KNOWN_SHA[month], prepare_sha256=prior.pilot_prepare.sha256(__file__),
                reused_source_sha256={Path(p).name:prior.pilot_prepare.sha256(p) for p in
                    [prior.__file__, prior.runner.__file__, prior.pilot_prepare.__file__]},
                npz_sha256=prior.pilot_prepare.sha256(output), npz_bytes=output.stat().st_size,
                source_id_overlap_training_pretraining_extra_negative=0,
                sampling=dict(known_seed=known_seed, outside_seed=unknown_seed, method='Uniform without replacement within group'),
                limitations=['Known cohorts previously evaluated; outside cohorts new for these models.',
                    'Artificial50/50 prevalence, sameCESNETnetwork, outside-head is not globally unseenclasses.',
                    'OriginalFebruary2025 temperature/thresholds unchanged; no model selection on these scores.'])
            prior.runner.atomic_json(manifest_path, manifest)
        outputs.extend([output,manifest_path])
        print('MONTHLY_COHORT_READY', month, json.dumps({k:manifest[k] for k in ['npz_bytes','npz_sha256','sampled_app_counts']}), flush=True)
    with zipfile.ZipFile(HERE/'evaluation/monthly_open_set.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
        for path in outputs: z.write(path,path.name)
    path = HERE/'evaluation/monthly_open_set.zip'
    print('MONTHLY_BUNDLE_READY',path.stat().st_size,prior.pilot_prepare.sha256(path),flush=True)


def self_check():
    prior.self_check()
    ppi=np.zeros((2,3,30),dtype=np.int32);ppi[:,1,:2]=[1,-1];ppi[:,2,:2]=100
    data=dict(X=ppi,id=np.arange(2,dtype=np.uint32),app=np.array([16,0],dtype=np.int16),
              y=np.array([0,-1],dtype=np.int64),date=np.full(2,'20250401',dtype='U8'))
    validate(data,'202504',[16])
    try: validate(data,'202505',[16])
    except AssertionError: pass
    else: raise AssertionError('Wrong-month data accepted')
    assert (data['date']=='20250401').all()
    print('PASS: unchanged data contract, correct month checked, original dates preserved')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--self-check',action='store_true');args=p.parse_args()
    self_check() if args.self_check else main()
