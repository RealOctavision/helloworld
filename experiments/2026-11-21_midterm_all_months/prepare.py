"""Package just the public packet metadata used by the three midterm tasks."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
CACHE = EXP / '2026-11-15_overnight53_local/data'


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    out = Path(sys.argv[1])
    out.mkdir(exist_ok=True, parents=True)
    config = EXP / '2026-10-30_midterm_restart/config.json'
    cohorts = json.loads(config.read_text())['cohorts']
    manifest = json.loads((CACHE / 'manifest.json').read_text())
    months = manifest['months']
    codes = sorted({c for group in cohorts.values() for c in group['codes']})
    for group in cohorts.values():
        assert [manifest['classes'][c] for c in group['codes']] == group['classes']
    source = {k: np.load(CACHE / f'{k}.npy', mmap_mode='r')
              for k in ('X', 'y', 'split', 'month', 'group_hash')}
    selected = np.flatnonzero(np.isin(source['y'], codes) & (source['split'] != 1))
    parts = []
    for offset in range(0, len(selected), 160_000):
        rows = selected[offset:offset + 160_000]
        x, y, split, month, gh = (a[rows] for a in source.values())
        expected = np.searchsorted([.7, .8, .9], gh[:, 0].astype('f8') / 2**64, side='right')
        assert np.array_equal(split, expected)
        signed = (x[:, 1] * x[:, 2]).astype('<i2')
        ipt = x[:, 0].astype('<u2')
        assert np.array_equal(ipt, x[:, 0]) and np.array_equal(np.sign(signed), x[:, 1])
        assert np.array_equal(np.abs(signed), x[:, 2])
        path = out / f'pack_{len(parts):03}.npz'
        np.savez_compressed(path, size=signed, ipt=ipt, y=y.astype('u1'), split=split,
                            month=np.searchsorted(months, month).astype('u1'))
        parts.append(dict(name=path.name, sha256=sha(path), rows=len(rows)))
    protocol = dict(cohorts=cohorts, months=months, data='CESNET-QUICEXT-25-XS',
                    source_sha256=json.loads(config.read_text())['source_sha256'],
                    config_sha256=sha(config), partition=manifest['split'],
                    train_split=0, selection_split=2, test_split=3, parts=parts,
                    checkpoint_sha256=json.loads(config.read_text())['pretrained_sha256'],
                    seed=201, epochs=2, batch_size=512, peak_lr=0.0001,
                    expected={k:manifest['counts'][k]['by_month'] for k in ('train','selection','test')})
    (out / 'protocol.json').write_text(json.dumps(protocol, indent=2))
    (HERE / 'protocol.json').write_text(json.dumps(protocol, indent=2))
    print(len(selected), 'unique source rows', len(parts), 'parts',
          sum((out / p['name']).stat().st_size for p in parts), 'bytes', flush=True)


if __name__ == '__main__':
    main()
