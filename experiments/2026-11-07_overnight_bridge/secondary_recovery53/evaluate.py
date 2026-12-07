"""Verify matched raw predictions against the existing 53-way study on the five named historical panels."""
import argparse
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent / 'all53'
DATA = HERE.parent / 'errors/hangouts53/data'
ROUTING = HERE.parent / 'secondary_route53'
sys.path.insert(0, str(STUDY))
from decisions import confirm
import paired as p

SEEDS = (501, 502)
PANELS = ('val202409', 'val202411', 'xs_202504', 'xs_202505', 'fresh_s_may')
ARMS = ('original', 'direct', 'rank_kd', 'full_kd', 'rank_ce')
S = 'student447_archived'
T = 'teacher_fusion'


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def dump(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def checked(path, known):
    value = sha(path)
    assert value == known, path
    return value


def fit_lock():
    return {str(seed): sha(HERE / f'seed_{seed}.json') for seed in SEEDS}


def load_model_api():
    path = HERE / 'model.py'
    spec = importlib.util.spec_from_file_location('secondary_recovery53_local_model', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def inputs(pop):
    assert pop in PANELS
    dev = pop.startswith('val')
    manifest = read(ROUTING / ('cutoffs.json' if dev else 'evaluation.json'))
    file = DATA / (pop + '.npz')
    expected = manifest['files'][file.name] if dev else manifest['populations'][pop]['data']
    checked(file, expected)
    with np.load(file) as z:
        d = {name: z[name] for name in ('X', 'y', 'id', 'day', 'weight')}
    n = len(d['id'])
    assert d['X'].shape == (n, 3, 30) and n == len(np.unique(d['id']))
    assert np.array_equal(np.unique(d['y']), np.arange(53))
    assert np.all(np.isfinite(d['weight']) & (d['weight'] > 0))
    return d, expected


def archived(pop, seed, ids):
    if pop.startswith('val'):
        file = DATA / f'{pop}_{seed}.npz'
        digest = checked(file, read(ROUTING / 'cutoffs.json')['files'][file.name])
        with np.load(file) as z:
            np.testing.assert_array_equal(z['id'], ids)
            out = [z[k].argmax(1) for k in (S, T)]
    else:
        file = STUDY / f'predictions/{pop}_{seed}.npz'
        digest = checked(file, read(STUDY / 'complete.json')['predictions'][file.name])
        with np.load(file) as z:
            np.testing.assert_array_equal(z['id'], ids)
            assert str(z['freeze']) == sha(STUDY / 'decision/selection.json')
            out = [z[k] for k in (S, T)]
    return *out, digest


def score():
    p.core.setup(1)
    api = load_model_api()
    design = fit_lock()
    outdir = HERE / 'predictions'
    outdir.mkdir(exist_ok=True)
    info = dict(arms=ARMS, panels=PANELS, fit=design, outcomes={}, script_sha256=sha(Path(__file__)),
                model_py_sha256=sha(HERE / 'model.py'))
    scores, services = [], []
    for pop in PANELS:
        d, data_hash = inputs(pop)
        for seed in SEEDS:
            path = outdir / f'{pop}_{seed}.npz'
            old, teacher, original_hash = archived(pop, seed, d['id'])
            bind = {'data_sha': data_hash, 'original_sha': original_hash, 'fit_sha': design[str(seed)],
                    'implementation': info['model_py_sha256']}
            if not path.exists():
                results = {'teacher': teacher}
                for arm in ARMS:
                    net = api.load_variant(seed, arm)
                    values = np.asarray(api.predict(net, d['X']))
                    assert values.shape == d['y'].shape and values.dtype.kind in 'iu'
                    assert np.all((values >= 0) & (values < 53))
                    if arm == 'original':
                        np.testing.assert_array_equal(values, old, err_msg=f'Full original parity {pop} {seed}')
                    results[arm] = values.astype('i2')
                    if hasattr(net, 'close'):
                        net.close()
                    del net
                    print(pop, seed, arm, 'predicted', len(values), flush=True)
                tmp = path.with_suffix('.tmp')
                with tmp.open('wb') as f:
                    np.savez_compressed(f, id=d['id'], **bind, **results)
                tmp.replace(path)
            with np.load(path) as z:
                np.testing.assert_array_equal(z['id'], d['id'])
                np.testing.assert_array_equal(z['original'], old)
                np.testing.assert_array_equal(z['teacher'], teacher)
                assert all(str(z[key]) == val for key, val in bind.items())
                for name in ('teacher', *ARMS):
                    basic, svc = confirm.metrics(d['y'], z[name], d['weight'])
                    group = dict(population=pop, seed=seed, model=name)
                    scores.append({**group, **basic})
                    services += [{**group, **row} for row in svc]
            info['outcomes'][path.name] = {**bind, 'prediction': sha(path), 'n': len(old),
                                           'archived_mismatches': 0, 'ids_order_verified': True}
    confirm.write_csv(HERE / 'scores.csv', scores)
    confirm.write_csv(HERE / 'services.csv', services)
    info['scores'] = sha(HERE / 'scores.csv')
    info['services'] = sha(HERE / 'services.csv')
    dump(HERE / 'evaluation.json', info)


if __name__ == '__main__':
    args = argparse.ArgumentParser()
    args.add_argument('--wait', action='store_true')
    opts = args.parse_args()
    if opts.wait:
        while not all((HERE / f'seed_{s}.json').exists() for s in SEEDS):
            time.sleep(20)
    score()
