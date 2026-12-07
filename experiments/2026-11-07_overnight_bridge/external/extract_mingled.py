"""Use public QUIC Initial metadata for ground truth. Inputs are the first 30 PPI only."""
from collections import Counter, defaultdict
import fnmatch
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import subprocess
import sys
import numpy as np
from plan_source import HERE,WORK,sha,bind

ROOT=HERE.parents[2]
OLD=ROOT/'experiments/2026-11-06_mixed20_paired_final/review'
L=ROOT/'side_experiments/2026-11-06_specificity53'
I=ROOT/'side_experiments/2026-11-06_overnight53/evaluation'
sys.path.insert(0,str(OLD))
from external_new_source import extract as parser
from external_tehran import collect,overlaps
from local_field_eval.evaluate import check_capture

NAMES=json.loads((ROOT/'side_experiments/2026-11-05_all_services/inventory.json').read_text())['classes']
OLD_NAMES=parser.CLASSES
assert set(OLD_NAMES)<set(NAMES) and len(NAMES)==53
EXTRA=Counter()
def hello(parts):
    name_proto=original_hello(parts)
    if name_proto is None:return None
    # The legacy routine has authenticated, reassembled and parsed this hello already.
    n=0
    while n in parts:n+=1
    h=parser.pull_client_hello(parser.Buffer(data=bytes(parts[i] for i in range(n))))
    if any(int(kind)==0xfe0d for kind,_ in h.other_extensions):
        EXTRA['ech_including_grease']+=1
        return None
    return name_proto

def service(host):
    matches=set()
    for row in parser.RULES:
        patterns=[t.strip() for t in row['Domains'].split(',')]
        if any(fnmatch.fnmatchcase(host,t) or t.startswith('*.') and host==t[2:] for t in patterns):
            matches.add(row['Tag'])
    named={t for t in matches if not t.endswith('-background')}
    chosen=named or matches
    if len(chosen)!=1:return None
    return next(iter(chosen))

# This process uses the frozen parser with a 53-name map and an ECH rejection policy.
original_hello=parser.observed_hello
parser.observed_hello=hello
parser.tag=service
parser.CLASSES=NAMES

def check_refs(x):
    k,legacy=overlaps.exclude_overlaps(x,json.loads((OLD/'external_tehran/reference_lock.json').read_text()))
    keys=list(parser.canonical_rows(x))
    subset=set(keys)
    hit={}
    refs={}
    bank=I/'secondary_index'
    manifest=json.loads((bank/'index_manifest.json').read_text())
    src=bank/'keys.v360'
    assert sha(src)==manifest['files'][src.name]
    mem=np.memmap(src,dtype='V360',mode='r',shape=(manifest['rows'],))
    raw=np.array(keys,dtype='V360')
    pos=np.searchsorted(mem,raw)
    in_index=(pos<len(mem)) & (mem[np.minimum(pos,len(mem)-1)]==raw)
    k&=~in_index
    hit['XS_and_53_model_lineage']=int(in_index.sum())
    refs['XS_and_53_model_lineage']={'rows':len(mem),'sha256':manifest['files'][src.name]}
    files=[(Path('/private/tmp/capstone-tehran.sEbQ9K/sample.npz'),'x')]
    hist=ROOT/'side_experiments/2026-11-05_temporal_robustness/mixed20'
    for pattern in ['history_*.npz','recent_*.npz','val_*.npz']:
        files.extend((z,'X') for z in sorted(hist.glob(pattern)))
    for folder,pattern in [(L/'new_records','new_*.npz'),(L/'unused_may','s_202505.npz'),(I/'secondary_sample','medium_*.npz'),
                           (ROOT/'side_experiments/2026-11-06_drift_followup/fresh_negatives','*.npz')]:
        files.extend((z,'X') for z in sorted(folder.glob(pattern)))
    for file,field in files:
        label=str(file.relative_to(ROOT)) if file.is_relative_to(ROOT) else 'ITC-Net-Blend-60'
        with np.load(file,allow_pickle=False) as z:
            if field not in z.files:continue
            arr=z[field]
        found=subset.intersection(parser.canonical_rows(arr))
        match=np.array([key in found for key in keys],dtype=bool)
        k&=~match
        hit[label]=int(match.sum())
        refs[label]={'rows':len(arr),'sha256':sha(file)}
    return k,dict(legacy=legacy,additional_hits=hit,additional_references=refs)

def run():
    source=json.loads((HERE/'source_lock.json').read_text())
    assert source['protocol']==sha(HERE/'PROTOCOL.md')
    parser_sources=[Path(parser.__file__),Path(collect.__file__),Path(overlaps.__file__),OLD/'local_field_eval/evaluate.py',
          ROOT/'research/2026-09-22_plan_support/data/servicemap.csv',Path(__file__),HERE/'source_lock.json',
          ROOT/'side_experiments/2026-11-06_specificity53/external/tong.py']
    bind(HERE/'extract_lock.json',dict(dependencies={str(f.relative_to(ROOT)):sha(f) for f in parser_sources},
                                       classes=NAMES, mixed20=OLD_NAMES))
    receipts=[]
    by_input=defaultdict(list)
    captures=set()
    for session,item in enumerate(source['sources']):
        file=WORK/(item['uid']+'.rar')
        assert sha(file)==item['sha256']
        listing=subprocess.check_output(['bsdtar','-tf',str(file)],text=True).splitlines()
        members=sorted(n for n in listing if n.lower().endswith(('.pcap','.pcapng')))
        for member in members:
            idx=len(receipts)
            receipt=dict(capture=idx,session=session,site=item['site'],archive=item['uid'])
            try:
                raw=collect.read_member(file,member)
                digest=hashlib.sha256(raw).hexdigest()
                receipt.update(bytes=len(raw),sha256=digest)
                if digest in captures:
                    receipt['status']='duplicate_capture'
                else:
                    check_capture(raw)
                    rows,audit=parser.analyze(idx,{},raw)
                    receipt.update(audit,status='processed')
                    for row in rows:
                        key=next(parser.canonical_rows(row['x'][None]))
                        by_input[key].append((row['label'],idx,session,item['site']))
                    captures.add(digest)
            except (ValueError,IndexError,OSError,EOFError,AssertionError) as exc:
                receipt.update(status='capture_excluded',reason=type(exc).__name__+': '+str(exc)[:150])
            receipts.append(receipt)
        print(item['site'],session,'captures',len(members),'cumulative PPI',len(by_input),flush=True)
    ok=[]
    reasons=Counter()
    for key,rows in by_input.items():
        if len({v[0] for v in rows})!=1:
            reasons['contradictory_rows']+=len(rows)
            continue
        reasons['identical_beyond_first']+=len(rows)-1
        ok.append((key,rows[0]))
    x=np.frombuffer(b''.join(v[0] for v in ok),dtype='<i4').reshape(-1,3,30)
    keep,overlap=check_refs(x)
    rows=[v[1] for v,k in zip(ok,keep,strict=True) if k]
    np.savez_compressed(HERE/'sample.npz',X=x[keep],y=np.array([v[0] for v in rows],dtype='i2'),
                        capture=np.array([v[1] for v in rows],dtype='i4'),session=np.array([v[2] for v in rows],dtype='i2'),
                        site=np.array([v[3] for v in rows],dtype='U8'))
    bind(HERE/'extraction.json',dict(source=sha(HERE/'source_lock.json'),extraction_lock=sha(HERE/'extract_lock.json'),
        sample=sha(HERE/'sample.npz'),receipts=receipts,statuses=dict(Counter(r['status'] for r in receipts)),
        reasons=dict(sum((Counter(r.get('reasons',{})) for r in receipts),Counter())), hello_exclusions=dict(EXTRA),
        dedup=dict(reasons),overlap=overlap,retained=len(rows),represented=len({v[0] for v in rows}),
        sites={site:dict(Counter(NAMES[v[0]] for v in rows if v[3]==site)) for site in ['Qom','Baghdad','Tehran']}))
    print('finished',len(rows),'rows',len(set(v[0] for v in rows)),'services',flush=True)

if __name__=='__main__':run()
