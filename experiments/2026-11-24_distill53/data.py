from pathlib import Path
import json
import os

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
DATA = EXP / '2026-11-18_final_headtohead'
VISIBLE = EXP / '2026-11-19_ads_drift/cache'
DOMAIN = EXP / '2026-11-22_domain_cnn'
SCORES = DOMAIN / 'scores/ens_g4w3'
TEACHER = EXP / '2026-11-22_reranker_v2/runs/rv2_ensg4w3'
OLD = EXP / '2026-11-19_app_classifier'
CACHE = Path(os.environ.get('QUIC_DISTILL_CACHE', HERE / '.cache'))
CACHE.mkdir(exist_ok=True, parents=True)
LOCK = json.loads((TEACHER/'selected.json').read_text())
CLASSES = LOCK['labels']

def array(folder, name):
    return np.load(folder / (name + '.npy'), mmap_mode='r', allow_pickle=False)

class FlowSet:
    def __init__(self, name):
        self.name = name
        fresh = name == 'fresh11k'
        side = EXP/'2026-11-22_reranker_v2/cache'/name if fresh else VISIBLE/name
        source = side if name in ('blind','spare','fresh11k') else DATA/('test' if name=='test' else 'selection')
        self.x, self.s, self.id = [array(source,k) for k in ('X','s','id')]
        self.ix = None if source == side else array(side,'ix')
        self.y = array(side,'y')
        self.visible = [array(side,k) for k in ('header','events','tls_type')]
        self.z = array(SCORES/name,'z')
        assert all(len(a)==len(self.y) for a in [*self.visible,self.z])
        if self.ix is not None:
            assert np.array_equal(self.y,array(source,'y')[self.ix])

    def original(self,rows):
        return rows if self.ix is None else self.ix[rows]

    def batch(self,rows):
        cols = self.original(rows)
        return self.x[cols], self.s[cols], *(v[rows] for v in self.visible)

def dump(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+'\n')
    tmp.replace(path)
