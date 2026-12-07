"""Identify admissible matched socket triplets without consulting any predictions."""
from collections import Counter,defaultdict
from pathlib import Path
import json,sys
import numpy as np
HERE=Path(__file__).resolve().parent;D=HERE.parents[1]
sys.path.insert(0,str(HERE.parent))
import extract_mingled as ext
def ppi(row):
    a=np.array(row['ppi'],dtype='<i4');n=a.shape[1];assert a.shape==(3,n) and 0<n<=30
    out=np.zeros((3,30),dtype='<i4');out[:,:n]=a;return out
def main():
    meta=json.loads((HERE/'collection.json').read_text())
    assert ext.sha(HERE/'sessions.jsonl')==meta['data']
    raw=[json.loads(s) for s in (HERE/'sessions.jsonl').read_text().splitlines()]
    good=[r for r in raw if 'ppi' in r]
    x=np.stack([ppi(r) for r in good]) if good else np.empty((0,3,30),'<i4')
    ids=np.array([f"{r['block']}|{r['host']}|{r['arm']}" for r in good],dtype='U65')
    k,over=ext.check_refs(x) if len(x) else (np.zeros(0,bool),{})
    prior=set()
    for f in [D/'unseen_april/s_202504.npz',HERE.parent/'sample.npz',HERE.parent/'vis_pages/sample.npz']:
        with np.load(f) as z:prior.update(ext.parser.canonical_rows(z['X']))
    old=ext.L/'external/h3_socket_sessions.jsonl'
    for ln in old.read_text().splitlines():
        row=json.loads(ln)
        if 'ppi' in row:prior.add(ppi(row).tobytes())
    loc=Counter(a.tobytes() for a in x)
    extra=np.array([r.tobytes() in prior or loc[r.tobytes()]>1 for r in x],dtype=bool)
    k &= ~extra
    eligible=[r for r,i in zip(good,k,strict=True) if i]
    groups=defaultdict(list)
    for i,r in enumerate(eligible):groups[r['block'],r['host']].append(i)
    ok=np.zeros(len(eligible),bool)
    for i in groups.values():
        rr=[eligible[j] for j in i]
        if len(rr)==3 and len({tuple(r['http3_status']) for r in rr})==1:
            assert {r['arm'] for r in rr}=={'A1','A2','B'}
            ok[i]=True
    target=HERE/'sample.npz'
    np.savez_compressed(target,X=x[k],id=ids[k],y=np.array([ext.NAMES.index(r['service']) for r in eligible],dtype='i2'),
                        host=[r['host'] for r in eligible],block=[r['block'] for r in eligible],arm=[r['arm'] for r in eligible],complete=ok)
    ext.bind(HERE/'sample.json',dict(design=ext.sha(HERE/'design.json'),collect=ext.sha(HERE/'collection.json'),
             code=ext.sha(Path(__file__)),sample=ext.sha(target),eligible=len(eligible),complete_triplets=int(ok.sum()//3),
             first_sizes_by_arm={a:dict(Counter(str(r['ppi'][2][0]) for r in eligible if r['arm']==a)) for a in ('A1','A2','B')},
             packet_counts_by_arm={a:dict(Counter(str(r['packet_count']) for r in eligible if r['arm']==a)) for a in ('A1','A2','B')},
             rejected_extra=int(extra.sum()),overlap=over))
    print('eligible',len(eligible),'complete triplets',ok.sum()//3)
if __name__=='__main__':main()
