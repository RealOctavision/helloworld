from pathlib import Path
import json,hashlib
import numpy as np
from prepare_flowstats import extract,XS
HERE=Path(__file__).resolve().parent;OLD=HERE.parent/'2026-11-15_overnight53_local'
d=OLD/'data';out=HERE/'xs_reference';out.mkdir(exist_ok=True)
ix=np.load(d/'test_indices.npy');assert (np.load(d/'split.npy',mmap_mode='r')[ix]==3).all()
for k in ['X','y','id','month','day','group_hash']:
    np.save(out/f'{k}.npy',np.load(d/f'{k}.npy',mmap_mode='r')[ix])
meta=json.loads((d/'manifest.json').read_text())
(out/'manifest.json').write_text(json.dumps(dict(rows=len(ix),classes=meta['classes'],months=meta['months'],
    source='unchanged previously scored XS test',interpretation='Repeated-use regression reference; not a new untouched test',
    original_indices_sha256=hashlib.file_digest((d/'test_indices.npy').open('rb'),'sha256').hexdigest()),indent=2)+'\n')
extract(XS,['xs_reference'])
