"""Offline extraction of eligible public flows from the new fixed pages only."""
from collections import Counter,defaultdict
import hashlib,json,sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import extract_mingled as ext
from fetch_pages import WORK,S,A
def run():
    assert ext.sha(HERE/'PLAN.md')==S['protocol'] and ext.sha(A/'planned.json')==S['previous']
    preread=[HERE/'source_lock.json',Path(__file__),HERE/'fetch_pages.py',HERE.parent/'extract_mingled.py']
    ext.bind(HERE/'extract_lock.json',dict(files={p.name:ext.sha(p) for p in preread},parent=ext.sha(ext.HERE/'extract_lock.json')))
    seen=set()
    for f in [A/'extraction.json',A.parent/'extraction.json',ext.HERE/'extraction.json']:
        for row in json.loads(f.read_text())['receipts']:
            seen.update(row[k] for k in ('raw_sha256','sha256') if row.get(k))
    groups=defaultdict(list)
    receipts=[]
    for idx,item in enumerate(S['sources']):
        path=WORK/f'{idx:04}.pcap'
        entry=json.loads((WORK/f'{idx:04}.json').read_text())
        assert entry['freeze']==ext.sha(HERE/'source_lock.json')
        receipt=dict(capture=idx,attempts=entry['attempts'],page=item['page_hash'],host=item['host_hash'],stratum=item['stratum'])
        if 'sha256' not in entry:
            receipt['status']='undelivered'
        elif entry['sha256'] in seen:
            receipt['status']='duplicate'
        else:
            raw=path.read_bytes()
            assert hashlib.sha256(raw).hexdigest()==entry['sha256']
            try:
                ext.check_capture(raw)
                rows,meta=ext.parser.analyze(idx,{},raw)
                receipt.update(meta,status='processed')
                seen.add(entry['sha256'])
                for row in rows:
                    feat=next(ext.parser.canonical_rows(row['x'][None]))
                    groups[feat].append((idx,row['label']))
            except (ValueError,IndexError,EOFError,AssertionError) as exc:
                receipt.update(status='capture_excluded',reason=type(exc).__name__+': '+str(exc)[:150])
        receipts.append(receipt)
    kept=[(key,rows[0]) for key,rows in groups.items() if len({row[1] for row in rows})==1]
    x=np.frombuffer(b''.join(k for k,_ in kept),dtype='<i4').reshape(-1,3,30)
    mask,overlap=ext.check_refs(x)
    with np.load(ext.HERE/'sample.npz') as z:
        earlier=set(ext.parser.canonical_rows(z['X']))
    mask &= np.array([k not in earlier for k,_ in kept],dtype=bool)
    kept=[row for (_,row),ok in zip(kept,mask,strict=True) if ok]
    cap=np.array([i for i,c in kept],dtype='i4')
    y=np.array([c for i,c in kept],dtype='i2')
    np.savez_compressed(HERE/'sample.npz',X=x[mask],y=y,capture=cap,
            session=np.array([S['sources'][i]['page_hash'] for i in cap],dtype='U64'),
            site=np.array(['Technion' for _ in cap],dtype='U8'),
            selection=np.array(['unmapped' if S['sources'][i]['stratum']=='unmapped' else 'named' for i in cap],dtype='U8'))
    ext.bind(HERE/'extraction.json',dict(receipts=receipts,extraction_lock=ext.sha(HERE/'extract_lock.json'),sample=ext.sha(HERE/'sample.npz'),
            statuses=dict(Counter(r['status'] for r in receipts)),eligible_raw=sum(len(r) for r in groups.values()),
            dedup_eligible=len(mask),retained=len(y),classes=dict(Counter(ext.NAMES[c] for c in y)),overlap=overlap,
            ech_including_grease=ext.EXTRA['ech_including_grease']))
    print('new Web pages',len(y),len(set(y)),flush=True)
if __name__=='__main__':run()
