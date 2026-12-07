"""Bind previously unused author-listed pages before any capture or model readout."""
from collections import defaultdict,deque,Counter
from pathlib import Path,PurePosixPath
import hashlib,json,re,sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from extract_mingled import OLD, NAMES, service,bind,sha
A=OLD/'external_new_source/archive_extension'
def rank(s):return hashlib.sha256(('vis-new-pages-v1|'+s).encode()).hexdigest()
def interleave(lists,limit):
    queues=deque(deque(v) for v in lists if v)
    out=[]
    while queues and len(out)<limit:
        q=queues.popleft()
        out.append(q.popleft())
        if q:queues.append(q)
    return out
if __name__=='__main__':
    prior=json.loads((A/'planned.json').read_text())['selected']
    demo=json.loads((A.parent/'lock.json').read_text())['pcaps']
    old_basename={PurePosixPath(p['path']).name for p in prior+demo}
    old_pages={PurePosixPath(p['path']).parent.name for p in prior+demo}
    grouped=defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
    for line in (A/'candidate_files.jsonl').open():
        r=json.loads(line)
        parts=PurePosixPath(r['path']).parts
        if len(parts)!=4 or parts[0]!='VisQUIC' or parts[2] in old_pages or parts[3] in old_basename:continue
        match=re.match(r'^https?:__([a-z0-9.-]+)(?:_|/|$)',parts[2],re.I)
        if not match:continue
        host=match.group(1).lower().rstrip('.')
        name=service(host)
        grouped[name if name in NAMES else 'unmapped'][host][parts[2]].append(r)
    strata={}
    for name,hosts in grouped.items():
        byhost=[]
        for host in sorted(hosts,key=rank):
            pages=[]
            for page in sorted(hosts[host],key=rank):
                v=sorted(hosts[host][page],key=lambda s:rank(s['archive']+'|'+s['path']))
                pages.append([dict(**c,stratum=name,page_hash=rank(page),host_hash=rank(host)) for c in v[:(1 if name=='unmapped' else 2)]])
            byhost.append(interleave(pages,2 if name=='unmapped' else 20))
        strata[name]=interleave(byhost,100 if name=='unmapped' else 45)
    named=interleave([strata[n] for n in sorted(strata,key=rank) if n!='unmapped'],450)
    ordered=interleave([named,strata['unmapped']],len(named)+len(strata['unmapped']))
    selected=[]
    size=0
    for s in ordered:
        if len(selected)<450 and size+s['compressed']<=220_000_000:
            selected.append(s);size+=s['compressed']
    bind(HERE/'source_lock.json',dict(protocol=sha(HERE/'PLAN.md'),selector=sha(Path(__file__)),previous=sha(A/'planned.json'),
           catalogue=sha(A/'candidate_files.jsonl'),indices=sha(A/'indices.json'),omitted_pages=len(old_pages),sources=selected,
           compressed=size,strata=dict(Counter(s['stratum'] for s in selected)),pages=len({s['page_hash'] for s in selected})))
    print('captures/pages/bytes',len(selected),len({s['page_hash'] for s in selected}),size,flush=True)
