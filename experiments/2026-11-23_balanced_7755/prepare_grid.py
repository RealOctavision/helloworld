"""Train packs for the oversampling grid (2026-11-23): data cap x oversampling strength.
cap 30k: every service keeps min(its train rows, 30,000) random distinct flows; full: the whole 4,734,409-row train split
(cap 100k, backgrounds 200k). Evaluation splits reuse the packs already built by prepare.py (their parts are copied from
protocol.json). Writes protocol_cap30k.json and protocol_full.json here and in OUTDIR, plus the train packs in OUTDIR.
usage: python prepare_grid.py OUTDIR"""
import json
import sys
from pathlib import Path

import numpy as np

import prepare as base

H = Path(__file__).resolve().parent
SEED = 20261124


def build(out, tag, cap):
    ty = np.asarray(base.read(base.MATCH/'train', 'y'))
    assert base.digest(base.read(base.MATCH/'train', 'id')) == base.ORIG['splits']['train']['id_sha256']
    if cap is None:
        keep = np.arange(len(ty))
    else:
        rng = np.random.default_rng(SEED)
        keep = np.sort(np.concatenate([rng.choice(ix, min(cap, len(ix)), replace=False)
                                       for ix in (np.flatnonzero(ty == c) for c in range(53))]))
    support = np.bincount(ty[keep], minlength=53)
    x, y, s = base.read(base.MATCH/'train', 'X'), base.read(base.MATCH/'train', 'y'), base.read(base.MATCH/'train', 's')
    parts = []
    for lo in range(0, len(keep), 120000):
        sl = keep[lo:lo+120000]
        xx = np.asarray(x[sl])
        size = (xx[:, 2]*xx[:, 1]).astype('i2')
        ipt = xx[:, 0].astype('u2')
        assert np.array_equal(np.sign(size), xx[:, 1]) and np.array_equal(abs(size), xx[:, 2]) and np.array_equal(ipt, xx[:, 0])
        fields = dict(size=size, ipt=ipt, y=np.asarray(y[sl]).astype('u1'), s=np.asarray(s[sl]).astype('f4', copy=False))
        dest = out/f'pack_train{tag}_{lo:08d}.npz'
        import zipfile
        with zipfile.ZipFile(dest, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=1) as z:
            for key, val in fields.items():
                with z.open(key+'.npy', 'w') as handle:
                    np.lib.format.write_array(handle, np.ascontiguousarray(val), allow_pickle=False)
        parts.append(dict(name=dest.name, split='train', lo=lo, hi=min(lo+120000, len(keep)), sha256=base.sha(dest)))
    P = json.loads((H/'protocol.json').read_text())
    P.pop('balanced')
    P['base_n'] = len(keep)
    P['capped'] = dict(cap=cap, rows=len(keep), seed=SEED, source='2026-11-18_final_headtohead/train',
                       source_id_sha256=base.ORIG['splits']['train']['id_sha256'])
    P['splits']['train'] = dict(rows=len(keep), id_sha256=base.digest(base.read(base.MATCH/'train', 'id')[keep]), support=support.tolist())
    P['parts'] = parts + [p for p in P['parts'] if p['split'] != 'train']
    for dest in (out, H):
        (dest/f'protocol_{tag}.json').write_text(json.dumps(P, ensure_ascii=False, indent=2)+'\n')
    print('Prepared', tag, len(keep), 'rows', len(parts), 'train shards; support min/max', support.min(), support.max(), flush=True)


if __name__ == '__main__':
    out = Path(sys.argv[1])
    build(out, 'cap30k', 30000)
    build(out, 'full', None)
