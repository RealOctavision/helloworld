"""Extend the existing 12-month protocol to all labels, in original XS row order."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np
import tables

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0, str(BASE/'flow_calibration'))
from prepare import CACHE, SOURCE, FIELDS, digest


def main(out):
    out.mkdir(parents=True, exist_ok=True)
    p = json.loads((BASE/'flow_calibration/protocol.json').read_text())
    manifest = json.loads((CACHE/'manifest.json').read_text())
    assert digest(SOURCE) == p['source_sha256']
    x,y,ids,months,split = [np.load(CACHE/f'{key}.npy',mmap_mode='r')
                            for key in ('X','y','id','month','split')]
    stats = np.lib.format.open_memmap(out/'joined.npy',mode='w+',dtype='f4',shape=(len(y),37))
    pos = 0
    with tables.open_file(SOURCE) as h:
        for node in sorted(h.root.flows._f_iter_nodes(),key=lambda t:t.name):
            records = node.read()
            sl = slice(pos,pos+len(records))
            assert np.array_equal(records['ID'],ids[sl]) and np.array_equal(records['APP'],y[sl])
            assert (months[sl] == int(node.name[1:7])).all()
            values = np.column_stack([records[key] for key in FIELDS]).astype('f4')
            assert np.isfinite(values).all() and (values>=0).all()
            stats[sl] = values
            pos = sl.stop
    assert pos == len(y) == manifest['rows']
    stats.flush()

    def pack(lo):
        sl=slice(lo,min(lo+120_000,len(y)))
        path=out/f'pack_{lo//120_000:03d}.npz'
        z=x[sl]
        np.savez_compressed(path,size=(z[:,1]*z[:,2]).astype('i2'),ipt=z[:,0].astype('u2'),
                            stats=stats[sl],y=y[sl].astype('u1'),split=split[sl],
                            month=np.searchsorted(p['months'],months[sl]).astype('u1'))
        return dict(name=path.name,rows=sl.stop-lo,sha256=digest(path))
    with ThreadPoolExecutor(4) as pool:
        p['parts']=list(pool.map(pack,range(0,len(y),120_000)))
    p.update(cohorts={'all53':dict(classes=manifest['classes'],codes=list(range(53)))},
             base_models={},base_predictions={})
    assert len(manifest['classes']) == 53 and sum(s['rows'] for s in p['parts']) == len(y)
    for part,c in manifest['counts'].items():
        assert p['expected'][part] == c['by_month']
    for dest in (out,HERE):
        (dest/'protocol.json').write_text(json.dumps(p,indent=2)+'\n')
    print('Prepared',len(y),'rows;',len(p['parts']),'shards',flush=True)


if __name__=='__main__':
    main(Path(sys.argv[1]))
