"""One immutable expert and taxonomy per process. Infer only original-model routed rows."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
D = HERE.parent
ROOT = D.parents[1]
HIST = ROOT / 'side_experiments/2026-11-05_temporal_robustness'
DATA = D / 'errors/hangouts53/data'
DEV = ('val202409', 'val202411')
TEST = ('xs_202504', 'xs_202505', 'fresh_s_may')
BASE = {'teacher': 'teacher_fusion', 'student': 'student447_archived'}
sys.path.insert(0, str(HIST))
import replay_core as rc


def write_npz(path, **data):
    tmp = path.with_suffix('.tmp')
    with tmp.open('wb') as f:
        np.savez_compressed(f, **data)
    tmp.replace(path)


def inputs(pop, seed):
    panel = DATA / f'{pop}.npz'
    src = DATA / f'{pop}_{seed}.npz'
    with np.load(panel) as data, np.load(src) as p:
        ids = data['id']
        np.testing.assert_array_equal(ids, p['id'])
        assert len(ids) == len(np.unique(ids))
        q = {label: p[name] for label, name in BASE.items()}
        assert all(x.shape == (len(ids), 53) and np.isfinite(x).all() for x in q.values())
        if pop in TEST:
            fixed = D / f'all53/predictions/{pop}_{seed}.npz'
            registry = rc.read(D / 'all53/complete.json')
            assert rc.sha(fixed) == registry['predictions'][fixed.name]
            with np.load(fixed) as old:
                np.testing.assert_array_equal(ids, old['id'])
                for role, prob in q.items():
                    np.testing.assert_array_equal(prob.argmax(1), old[BASE[role]])
        else:
            files = rc.read(D/'secondary_route53/cutoffs.json')['files']
            assert rc.sha(src) == files[src.name] and rc.sha(panel) == files[panel.name]
        return ids, data['X'], q


@torch.inference_mode()
def run(tag, seed, phase):
    assert rc.sha(HERE/'PLAN.md') == (HERE/'protocol.sha256').read_text().split()[0]
    if phase == 'test':
        assert (HERE/'gates.json').exists()
    rc.setup()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    protocol = rc.read(HIST/'protocol.json')
    labels = rc.read(ROOT/'side_experiments/2026-11-05_all_services/inventory.json')['classes']
    expert_seed = protocol['seeds'][tag][seed - 501]
    codes = np.asarray(protocol['cohorts'][tag]['codes'])
    assert [labels[i] for i in codes] == protocol['cohorts'][tag]['classes']
    bindings = rc.read(D/'cross_cohort/weight_lock.json')['files']
    for file in ['protocol.json', 'replay_core.py', f'{tag}/teacher_selected.json', f'{tag}/prefix3_selected.json']:
        target = HIST / file
        assert rc.sha(target) == bindings[str(target.relative_to(ROOT))]
    experts = {'teacher': rc.Teacher(tag, expert_seed), 'student': rc.Student(tag, expert_seed, 'prefix3')}
    for pop in (DEV if phase == 'dev' else TEST):
        ids, x, base = inputs(pop, seed)
        dest = HERE / f'cache/{pop}_{seed}_{tag}.npz'
        record = {}
        for role in BASE:
            ix = np.flatnonzero(np.isin(base[role].argmax(1), codes))
            q = experts[role].prob(x[ix])
            assert q.shape == (len(ix), len(codes)) and np.isfinite(q).all() and q.min() >= -1e-14
            np.testing.assert_allclose(q.sum(1), 1.0, atol=3e-5)
            record[role+'_ix'] = ix
            record[role+'_prob'] = q
        write_npz(dest, id=ids, **record)
        print('cached', pop, seed, tag, {r:len(record[r+'_ix']) for r in BASE}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag', choices=('google20','nongoogle13'))
    parser.add_argument('seed', type=int, choices=(501,502))
    parser.add_argument('phase', choices=('dev','test'))
    args = parser.parse_args()
    run(args.tag, args.seed, args.phase)
