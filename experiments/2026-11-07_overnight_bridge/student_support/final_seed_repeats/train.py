"""Repeat only the final training seed of each fixed operating lineage."""
import argparse
from pathlib import Path
import sys
import time

import numpy as np
import torch

OUT = Path(__file__).resolve().parent
P = OUT.parent
sys.path.insert(0, str(P))
import support as st

SEEDS = (301, 302, 303, 304, 305)
ARM = 'expanded_KD'


def get_probabilities(source, x, ids, draws, folder):
    original_path = P / f'soft_{source}.npz'
    original = st.rc.read(P / f'seed_{source}.json')['n']
    assert st.rc.sha(original_path) == original['soft_sha']
    required = np.unique(np.concatenate([rows.ravel() for rows in draws.values()]))
    cache = folder / 'target_completion.npz'
    order = np.argsort(ids)
    with np.load(original_path) as z:
        assert str(z['teacher']) == st.rc.sha(st.D / 'teacher/extended/champion_lock.json')
        previous = order[np.searchsorted(ids[order], z['id'])]
        np.testing.assert_array_equal(ids[previous], z['id'])
        q = np.zeros((len(x), 20), 'f4')
        q[previous] = z['q']
    missing = np.setdiff1d(required, previous)
    if not cache.exists():
        sys.path.insert(0, str(st.D / 'teacher'))
        from drive import bind
        bind()
        from extended import Teacher
        t = Teacher(source, 'champion')
        check = np.random.default_rng(11072026).choice(previous, 256, replace=False)
        sample = t.prob(x[check])
        err = float(np.max(abs(q[check] - sample)))
        assert err < 2e-5
        extra = t.prob(x[missing])
        np.testing.assert_allclose(extra.sum(1), 1., atol=2e-5)
        assert np.isfinite(extra).all()
        with cache.with_suffix('.tmp').open('wb') as handle:
            np.savez_compressed(handle, id=ids[missing], q=extra, check_max=err)
        cache.with_suffix('.tmp').replace(cache)
    with np.load(cache) as z:
        np.testing.assert_array_equal(z['id'], ids[missing])
        q[missing] = z['q']
        err = float(z['check_max'])
    return torch.from_numpy(q), dict(original_cache_sha=st.rc.sha(original_path),
                                      original_cache_rows=len(previous), required=len(required),
                                      fresh_rows=len(missing), fresh_cache_sha=st.rc.sha(cache),
                                      old_score_max_abs_diff=err)


def run(source):
    folder = OUT / f't{source}'
    folder.mkdir(exist_ok=True)
    original = st.rc.read(P / f'{ARM}_{source}.json')
    parent = st.load_base(source, source, 'KD')
    assert st.weights_hash(parent) == original['parent']
    x, y, ids, mo, _, counts = st.bank(source)
    draws = {s: st.stream(s, y, mo)[0] for s in SEEDS}
    assert original['sampling'] == st.sha_array(draws[source])
    assert st.STEPS == 3000 and st.BATCH == 128
    digest = st.rc.sha(P / f'{ARM}_{source}.pt')
    assert digest == original['sha'] == st.rc.read(P/'lock.json')['checkpoints'][str(source)][ARM]
    q, provenance = get_probabilities(source, x, ids, draws, folder)
    provenance.update(bank_counts=counts, parent=st.weights_hash(parent), original_sha=digest,
                      lock_sha=st.rc.sha(P/'lock.json'), source=source, program=st.rc.sha(Path(__file__)),
                      fit_code=st.rc.sha(P/'support.py'), plan=st.rc.sha(OUT/'PLAN.md'),
                      bank_ids_sha=st.sha_array(ids), q_shape=list(q.shape))
    assert provenance['fit_code'] == st.rc.read(P/'design.json')['program']
    st.rc.dump(folder/'source.json', provenance)
    x, y = torch.from_numpy(x), torch.from_numpy(y)
    # st.fit's HERE is only its output directory. BASE/teacher/parent references stay immutable.
    st.HERE = folder
    for fit_seed in SEEDS:
        start = time.monotonic()
        record = original if fit_seed == source else st.fit(fit_seed, ARM, parent, x, y, q, draws[fit_seed])
        assert record['sampling'] == st.sha_array(draws[fit_seed]) and record['parent'] == provenance['parent']
        print('done', source, fit_seed, round(time.monotonic()-start,1), record['distinct'], flush=True)
    records = [original if s == source else st.rc.read(folder/f'{ARM}_{s}.json') for s in SEEDS]
    assert all(len({r[k] for r in records}) == 5 for k in ('sampling', 'dropout_end', 'jitter_end', 'sha'))
    st.rc.dump(folder/'complete.json', {str(s): r['sha'] for s,r in zip(SEEDS,records,strict=True)})


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('source', type=int, choices=(301,302))
    st.setup()
    run(p.parse_args().source)
