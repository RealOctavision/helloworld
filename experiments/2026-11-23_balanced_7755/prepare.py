"""Packs for the balanced-data control (professor's suggestion, 2026-11-23).
Every service is trained on exactly N distinct flows of the wide-head recipe's train split, N = the smallest service
(chrome-remotedesktop, 7,755), so 53 x 7,755 = 411,015 rows. No service is repeated more often than another.
calibration / base_valid / selection / test are the same rows as the original recipe; their ids and supports are checked
against 2026-11-22_domain_cnn/protocol.json. The XS test is not packed (its joined stats file no longer exists).
usage: python prepare.py OUTDIR"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import sys
import zipfile

import numpy as np

H = Path(__file__).resolve().parent
E = H.parent
ORIG = json.loads((E/'2026-11-22_domain_cnn/protocol.json').read_text())
MATCH = E/'2026-11-18_final_headtohead'
DATA = E/'2026-11-15_target90_colab/data'
FRESH = E/'2026-11-18_report_followup/remote/fresh'
SEED = 20261123


def read(folder, key):
    return np.load(folder/(key+'.npy'), mmap_mode='r')


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def digest(ids):
    return hashlib.sha256(np.asarray(ids, dtype='<i8')).hexdigest()


def priority(ids):
    z = ids.astype('u8') + np.uint64(202611150053)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xbf58476d1ce4e5b9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94d049bb133111eb)
    return (z ^ (z >> np.uint64(31))).astype('f8') / 2**64


def main(out):
    out.mkdir(exist_ok=True, parents=True)
    months = ORIG['months']
    ty = np.asarray(read(MATCH/'train', 'y'))
    assert digest(read(MATCH/'train', 'id')) == ORIG['splits']['train']['id_sha256']
    support = np.bincount(ty, minlength=53)
    assert support.tolist() == ORIG['splits']['train']['support']
    n = int(support.min())
    rng = np.random.default_rng(SEED)
    keep = np.sort(np.concatenate([rng.choice(np.flatnonzero(ty == c), n, replace=False) for c in range(53)]))
    assert np.bincount(ty[keep], minlength=53).tolist() == [n]*53 and len(np.unique(keep)) == len(keep)
    cal_ids = read(MATCH/'calibration', 'id')
    assert np.array_equal(read(DATA, 'id')[read(DATA, 'calibration_indices')], cal_ids)
    cp = read(DATA, 'id')[read(DATA, 'calibration_probe')]
    basecal = np.isin(cal_ids, cp)
    assert np.array_equal(cal_ids[basecal], cp)
    manifest = {k: ORIG[k] for k in ['cohorts', 'months', 'base', 'tree', 'train_population']}
    manifest.update(base_n=len(keep), splits={}, parts=[],
                    balanced=dict(per_service=n, rows=len(keep), seed=SEED, source='2026-11-18_final_headtohead/train',
                                  source_rows=len(ty), source_id_sha256=ORIG['splits']['train']['id_sha256']))
    raw = {}
    for name in ['train', 'calibration', 'base_valid', 'selection', 'test']:
        folder = {'base_valid': DATA}.get(name, MATCH/name)
        ix = {'train': keep, 'base_valid': read(DATA, 'selection_probe')}.get(name)
        ids = read(folder, 'id')
        selids = ids[ix] if ix is not None else ids
        y = read(folder, 'y')
        sy = np.asarray(y[ix] if ix is not None else y)
        if name != 'train':
            assert digest(selids) == ORIG['splits'][name]['id_sha256'], name
            assert np.bincount(sy, minlength=53).tolist() == ORIG['splits'][name]['support'], name
        probe = (priority(ids) < .25) if name in ('calibration', 'selection') else None
        stats = None if name == 'base_valid' else read(folder, 's')
        month = read(FRESH, 'month') if name == 'test' else None
        raw[name] = (read(folder, 'X'), y, ix, stats, month, probe)
        manifest['splits'][name] = dict(rows=len(selids), id_sha256=digest(selids), support=np.bincount(sy, minlength=53).tolist())
        print('SPLIT', name, len(selids), flush=True)

    def pack(spec):
        name, lo, hi = spec
        x, y, ix, s, m, probe = raw[name]
        sl = ix[lo:hi] if ix is not None else slice(lo, hi)
        xx = np.asarray(x[sl])
        size = (xx[:, 2]*xx[:, 1]).astype('i2')
        ipt = xx[:, 0].astype('u2')
        assert np.array_equal(np.sign(size), xx[:, 1]) and np.array_equal(abs(size), xx[:, 2]) and np.array_equal(ipt, xx[:, 0])
        fields = dict(size=size, ipt=ipt, y=np.asarray(y[sl]).astype('u1'))
        if s is not None:
            fields['s'] = np.asarray(s[sl]).astype('f4', copy=False)
        if m is not None:
            mi = np.searchsorted(months, m[sl])
            assert np.array_equal(np.asarray(months)[mi], m[sl])
            fields['month'] = mi.astype('u1')
        if probe is not None:
            fields['probe'] = probe[sl]
        if name == 'calibration':
            fields['basecal'] = basecal[sl]
        dest = out/f'pack_{name}_{lo:08d}.npz'
        with zipfile.ZipFile(dest, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=1) as z:
            for key, val in fields.items():
                with z.open(key+'.npy', 'w') as handle:
                    np.lib.format.write_array(handle, np.ascontiguousarray(val), allow_pickle=False)
        return dict(name=dest.name, split=name, lo=lo, hi=hi, sha256=sha(dest))

    chunks = [(s, lo, min(lo+120000, v['rows'])) for s, v in manifest['splits'].items() for lo in range(0, v['rows'], 120000)]
    with ThreadPoolExecutor(5) as pool:
        manifest['parts'] = list(pool.map(pack, chunks))
    for dest in (out, H):
        (dest/'protocol.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+'\n')
    print('Prepared', len(chunks), 'shards', 'per_service', n, 'train_rows', len(keep), flush=True)


if __name__ == '__main__':
    main(Path(sys.argv[1]))
