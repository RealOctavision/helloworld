"""Join the flow export with the previous experiment by exact source ID."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import tables

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
EXP = BASE.parent
CACHE = EXP / '2026-11-15_overnight53_local/data'
SOURCE = EXP.parent / 'research/2026-09-22_plan_support/data/CESNET-QUICEXT-25-XS.h5'
FIELDS = ['BYTES', 'BYTES_REV', 'PACKETS', 'PACKETS_REV', 'PHIST_SRC_SIZES',
          'PHIST_DST_SIZES', 'DURATION', 'PHIST_SRC_IPT', 'PHIST_DST_IPT']


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    out = Path(sys.argv[1])
    out.mkdir(exist_ok=True, parents=True)
    p = json.loads((BASE/'protocol.json').read_text())
    assert digest(SOURCE) == p['source_sha256']
    data = {s: np.load(CACHE / f'{s}.npy', mmap_mode='r') for s in ('X','y','id','month','split')}
    s = np.lib.format.open_memmap(out/'joined-stats.npy', mode='w+', dtype='<f4',
                                  shape=(len(data['y']),37))
    pos = 0
    with tables.open_file(SOURCE) as h:
        for node in sorted(h.root.flows._f_iter_nodes(), key=lambda node:node.name):
            record = node.read()
            sl = slice(pos,pos+len(record))
            assert np.array_equal(record['ID'],data['id'][sl])
            assert np.array_equal(record['APP'],data['y'][sl])
            assert (data['month'][sl] == int(node.name[1:7])).all()
            stats = np.column_stack([record[f] for f in FIELDS]).astype('f4')
            assert stats.shape == (len(record),37) and np.isfinite(stats).all() and (stats>=0).all()
            s[sl] = stats
            pos = sl.stop
    assert pos == len(s)
    selected = np.flatnonzero(np.isin(data['y'],list({c for g in p['cohorts'].values() for c in g['codes']})))
    parts = []
    for lo in range(0,len(selected),120_000):
        rows = selected[lo:lo+120_000]
        x = data['X'][rows]
        name = f'pack_{len(parts):03d}.npz'
        dst = out/name
        np.savez_compressed(dst, size=(x[:,1]*x[:,2]).astype('i2'), ipt=x[:,0].astype('u2'),
                            stats=s[rows], y=data['y'][rows].astype('u1'), split=data['split'][rows],
                            month=np.searchsorted(p['months'],data['month'][rows]).astype('u1'))
        parts.append(dict(name=name,rows=len(rows),sha256=digest(dst)))
    reference = json.loads((CACHE/'manifest.json').read_text())
    p['expected']['calibration'] = reference['counts']['calibration']['by_month']
    p.update(parts=parts, calibration_split=1, stats_fields=FIELDS,
             base_models={name:digest(BASE/'results'/f'{name}.pt') for name in p['cohorts']},
             base_predictions={name:digest(BASE/'results'/f'{name}_prediction.npy') for name in p['cohorts']},
             normalization='Project flow_features, 37 raw fields -> 69 columns',
             head='Frozen M2 logits + 69->256->128->C statistics-only residual; train on full train partition',
             head_epochs=3,head_batch=1024,head_lr=.001,
             decision='Calibration only, 3 coordinate sweeps for class offsets. Shrinkage in [0,.25,.5,.75,1] chosen on selection.')
    (out/'protocol.json').write_text(json.dumps(p, indent=2))
    (HERE/'protocol.json').write_text(json.dumps(p, indent=2))
    print('Merged',pos,'source IDs;',len(selected),'cohort rows;',len(parts),'shards',flush=True)


if __name__ == '__main__':
    main()
