"""Pair the delivered mixed20 models on two already archived external flow sets."""
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
D = HERE.parents[1]
ROOT = D.parents[1]
EXTERNAL_REVIEW = ROOT / 'experiments/2026-11-06_mixed20_paired_final/review'
sys.path.insert(0, str(D / 'earlier_release_only'))
from infer import build
from w47_utils import canonical, dump, load, names, sha, table


def array_hash(values):
    return hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest()


def load_inputs():
    archived = EXTERNAL_REVIEW / 'external_tehran'
    expected_hash = load(archived / 'extraction.json')['sample_sha256']
    candidates = sorted(Path('/private/tmp').glob('capstone-tehran.*/sample.npz'))
    tehran = next(p for p in candidates if sha(p) == expected_hash)
    technion = EXTERNAL_REVIEW / 'external_new_source/archive_extension/sample.npz'
    assert sha(technion) == load(technion.with_name('extraction.json'))['sample_sha256']
    fixed = load(archived / 'strong_students/eligibility_lock.json')['cohorts']
    assert load(archived / 'model_lock.json')['classes'] == names('mixed20')
    for site, path in [('Tehran', tehran), ('Technion', technion)]:
        with np.load(path, allow_pickle=False) as source:
            use = ~source['dirty'] if site == 'Technion' else slice(None)
            x = canonical(source['X' if site == 'Technion' else 'x'][use])
            y = source['y'][use].astype('<i4')
        locked = fixed[site]
        assert (len(y), len(np.unique(y))) == (locked['n'], locked['represented_services'])
        assert (array_hash(x), array_hash(y)) == (locked['canonical_x_sha256'], locked['ordered_y_int32_sha256'])
        yield site, x, y, sha(path)


@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.nnpack.set_flags(False)
    sites = list(load_inputs())
    source_files = load(D / 'earlier_release_only/lock.json')['files']
    archives = {k: v for k, v in source_files.items() if any(s in k for s in (
        '/deployment/champion_', '/deployed/champion_', '/portable/student_30'))}
    assert len(archives) == 6 and all(sha(ROOT / k) == v for k, v in archives.items())
    ref = list(csv.DictReader((D / 'teacher/extended/external.csv').open()))
    labels = names('mixed20')
    scores, pairs, services = [], [], []
    for seed in (301, 302):
        teacher = build('champion', seed)
        student = build('expanded_KD', seed)
        for site, x, y, _ in sites:
            hits = {}
            counts = np.bincount(y, minlength=len(labels))
            active = counts > 0
            for role, model in [('teacher', teacher), ('student', student)]:
                outputs = model(x)
                np.testing.assert_allclose(outputs[0].sum(axis=1), 1.0, atol=2e-5)
                for rule, output in zip(('raw', 'common'), outputs, strict=True):
                    assert output.shape == (len(y), len(labels)) and np.isfinite(output).all()
                    matched = output.argmax(axis=1) == y
                    correct = np.bincount(y[matched], minlength=len(labels))
                    if role == 'teacher' and rule == 'raw':
                        old = next(r for r in ref if r['site'] == site and r['family'] == 'champion' and int(r['seed']) == seed)
                        np.testing.assert_array_equal(correct, json.loads(old['hits']))
                    line = dict(site=site, seed=seed, model=role, decision=rule)
                    scores.append(dict(**line, n=len(y), observed=int(active.sum()), correct=int(matched.sum()),
                                       accuracy=float(matched.mean()), observed_recall=float((correct[active] / counts[active]).mean())))
                    services.extend(dict(**line, service=labels[k], n=int(counts[k]), correct=int(correct[k]))
                                    for k in np.flatnonzero(active))
                    hits[role, rule] = matched
            for rule in ('raw', 'common'):
                t, s = hits['teacher', rule], hits['student', rule]
                pairs.append(dict(site=site, seed=seed, decision=rule, n=len(y), both=int((t & s).sum()),
                                  teacher_only=int((t & ~s).sum()), student_only=int((s & ~t).sum()), neither=int((~s & ~t).sum())))
    for name, rows in [('scores', scores), ('services', services), ('paired', pairs)]:
        table(HERE / (name + '.csv'), rows)
    dump(HERE / 'receipt.json', dict(plan=sha(HERE / 'PLAN.md'), code=sha(Path(__file__)), archives=archives,
         inputs={name: h for name, _, _, h in sites}, output_hashes={k: sha(HERE / k) for k in ('scores.csv','services.csv','paired.csv')}))


if __name__ == '__main__':
    run()
