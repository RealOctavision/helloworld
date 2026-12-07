"""Route from the original 53 predictions only, then recover global output IDs."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
D = HERE.parent
ROOT = D.parents[1]
DATA = D / 'errors/hangouts53/data'
HIST = ROOT / 'side_experiments/2026-11-05_temporal_robustness'
TAGS = {'google': 'google20', 'nongoogle': 'nongoogle13'}
ROLES = {'teacher': 'teacher_fusion', 'student': 'student447_archived'}
DEV = ('val202409','val202411')
TEST = ('xs_202504','xs_202505','fresh_s_may')
H = 15


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def route(base, q53, codes, ix, expertise):
    np.testing.assert_array_equal(ix, np.flatnonzero(np.isin(base, codes)))
    conditional = q53[ix][:, codes].astype('f8')
    conditional /= conditional.sum(axis=1, keepdims=True)
    result = {}
    for mode, q in [('blend', .5*conditional+.5*expertise), ('hard', expertise)]:
        local = q.argmax(1)
        free = base.copy()
        free[ix] = codes[local]
        guard = free.copy()
        if H in codes:
            keep = base[ix] == H
            guard[ix[keep]] = H
            new_h = (free[ix] == H) & ~keep
            allowed = codes != H
            guard[ix[new_h]] = codes[allowed][q[new_h][:, allowed].argmax(1)]
        np.testing.assert_array_equal(base == H, guard == H)
        np.testing.assert_array_equal(np.isin(base,codes), np.isin(free,codes))
        np.testing.assert_array_equal(np.isin(base,codes), np.isin(guard,codes))
        result[mode,'free'] = free
        result[mode,'guard'] = guard
    return result


def confirm_specialist(pop, tag, seed, role, ids, codes, pred, ix, y):
    if pop != 'fresh_s_may':
        return None
    prior = D / 'cross_cohort' / f'{tag}_May' / f'{seed}.npz'
    name = 'teacher' if role == 'teacher' else 'prefix3'
    with np.load(prior) as z:
        all_source = np.flatnonzero(np.isin(y, codes))
        np.testing.assert_array_equal(ids[all_source], z['id'])
        np.testing.assert_array_equal(y[all_source], codes[z['y']])
        special = z[name+'_0.0']
        shared, r1, r2 = np.intersect1d(ix, all_source, return_indices=True, assume_unique=True)
        difference = int((pred[r1] != special[r2]).sum())
        assert difference/len(shared) < .0001
    return dict(original=sha(prior),compared=len(shared),unequal=difference)


def run(phase):
    assert sha(HERE/'PLAN.md') == (HERE/'protocol.sha256').read_text().split()[0]
    if phase == 'test':
        assert (HERE/'gates.json').exists()
    prof = read(HIST/'protocol.json')
    cohorts = {scope: np.array(prof['cohorts'][tag]['codes']) for scope,tag in TAGS.items()}
    assert len(set(cohorts['google']) & set(cohorts['nongoogle'])) == 0
    assert len(set(range(53))-set(np.concatenate(list(cohorts.values())))) == 20
    fixed = read(D/'secondary_route53/evaluation.json')['populations']
    report = {}
    for pop in (DEV if phase == 'dev' else TEST):
        data = DATA/f'{pop}.npz'
        source = sha(data)
        if pop in TEST:
            assert fixed[pop]['data'] == source
        with np.load(data) as src:
            panel = {k:src[k] for k in ('id','y','day','weight')}
        for seed in (501, 502):
            values = dict(panel)
            references = {}
            probs = DATA/f'{pop}_{seed}.npz'
            if pop in TEST:
                assert fixed[pop]['scores'][str(seed)]['prob'] == sha(probs)
            with np.load(probs) as z:
                np.testing.assert_array_equal(z['id'], panel['id'])
                for role, model in ROLES.items():
                    q53 = z[model].astype('f8')
                    np.testing.assert_allclose(q53.sum(1), 1., atol=3e-5)
                    base = q53.argmax(1)
                    sets = {}
                    for scope, tag in TAGS.items():
                        p = HERE/f'cache/{pop}_{seed}_{tag}.npz'
                        expert_seed = prof['seeds'][tag][seed-501]
                        with np.load(p) as exp:
                            np.testing.assert_array_equal(exp['id'], panel['id'])
                            ix, qexp = exp[role+'_ix'], exp[role+'_prob']
                        sets[scope] = route(base,q53,cohorts[scope],ix,qexp)
                        ref = confirm_specialist(pop,tag,expert_seed,role,panel['id'],cohorts[scope],qexp.argmax(1),ix,panel['y'])
                        references[role+'_'+scope] = dict(expert_sha=sha(p),prior_check=ref)
                    values[role+'_base'] = base.astype('u1')
                    for key, first in sets['google'].items():
                        second = sets['nongoogle'][key]
                        assert not np.any((first != base) & (second != base))
                        combined = np.where(first != base, first, second)
                        for scope, pred in [('google',first),('nongoogle',second),('both',combined)]:
                            values['__'.join((role,scope,*key))] = pred.astype('u1')
            dest = HERE/f'predictions/{pop}_{seed}.npz'
            tmp = dest.with_suffix('.tmp')
            with tmp.open('wb') as f:
                np.savez_compressed(f, **values)
            tmp.replace(dest)
            report[f'{pop}_{seed}'] = dict(source=source, raw=sha(probs), experts=references,output=sha(dest))
            print('routed',pop,seed,flush=True)
    target = HERE/f'bindings_{phase}.json'
    target.write_text(json.dumps(dict(protocol=sha(HERE/'PLAN.md'),cache=sha(HERE/'cache.py'),routing=sha(Path(__file__)), panels=report),indent=2,ensure_ascii=False)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('dev','test'))
    run(parser.parse_args().phase)
