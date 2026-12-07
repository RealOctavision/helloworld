"""Label-family audit only. Known official domain patterns are not model inputs.
Never export full per-flow SNI, addresses or connection IDs.
"""
from pathlib import Path
import csv,json,fnmatch
import numpy as np,tables
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
def save(name,rows):
 with (HERE/name).open('w',newline='',encoding='utf-8-sig')as f:
  w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
man=json.loads((HERE/'manifest.json').read_text());meta=np.load(HERE/'meta.npy',mmap_mode='r');features=np.load(HERE/'features.npy',mmap_mode='r');order=np.argsort(meta['id']);ids=meta['id'][order]
lookup={v:int(k)for k,v in man['services'].items()};families={};family_label={};fid=0
for r in csv.DictReader((ROOT/'research/2026-09-22_plan_support/data/servicemap.csv').open()):
 if r['Tag']not in lookup:continue
 pats=sorted(r['Domains'].split(', '),key=lambda p:('*'in p,-len(p),p));families[lookup[r['Tag']]]=[]
 for pat in pats+['unmatched_or_empty']:
  families[lookup[r['Tag']]].append((fid,pat));family_label[fid]=(r['Tag'],pat);fid+=1
labels=np.full(len(meta),-1,dtype='i2')
with tables.open_file(ROOT/'research/2026-09-22_plan_support/data/CESNET-QUICEXT-25-XS.h5')as h:
 for node in sorted(h.root.flows._f_iter_nodes(),key=lambda t:t.name):
  if node.name[1:7]not in ['202501','202504','202505']:continue
  r=node.read();pos=np.searchsorted(ids,r['ID']);safe=np.minimum(pos,len(ids)-1);ok=(pos<len(ids))&(ids[safe]==r['ID']);r=r[ok];dest=order[pos[ok]]
  for c,fams in families.items():
   m=r['APP']==c;di=dest[m];sni=r['QUIC_SNI'][m];assigned=np.full(len(di),fams[-1][0],dtype='i2');done=np.zeros(len(di),bool)
   for j,pat in fams[:-1]:
    # Diagnostic family includes the listed base domain as well as subdomains.
    # This is a grouping convention, not a claim to reproduce the labeler.
    if pat.startswith('*.'):match=np.char.endswith(sni,pat[1:].encode())|(sni==pat[2:].encode())
    else:match=sni==pat.encode()
    take=match&~done;assigned[take]=j;done|=match
   labels[di]=assigned
rows=[]
for mo in ['202501','202504','202505']:
 m=meta['month']==man['months'].index(mo)
 for j,(s,pat)in family_label.items():
  ii=np.flatnonzero(m&(labels==j))
  if not len(ii):continue
  nservice=int((m&(meta['app']==lookup[s])).sum());rows.append(dict(service=s,month=mo,domain_family=pat,n=len(ii),service_n=nservice,fraction=len(ii)/nservice,first_size1200_fraction=float((features[ii,16]==1200).mean())))
save('domain_family_distribution.csv',rows)
evalrows=[]
for path in (HERE/'evaluation_joins').glob('*.npz'):
 d=np.load(path);cohort,month=path.stem.rsplit('_',1);cs=man['cohorts'][cohort]['classes'];labs=labels[d['feature_row']];assert (labs>=0).all()
 for j in np.unique(labs):
  s,pat=family_label[int(j)];m=labs==j;yy=d['y'][m];assert np.all(yy==cs.index(s))
  for model in [2,5]:
   recall=(d['predictions'][model][:,m]==yy).mean(1)
   evalrows.append(dict(cohort=cohort,service=s,month=month,domain_family=pat,model=f'M{model}',n=int(m.sum()),recall=float(recall.mean()),sd=float(recall.std(ddof=1))))
save('domain_family_performance.csv',evalrows)
(HERE/'domain_status.json').write_text(json.dumps(dict(completed=True,rows=len(rows),evaluations=len(evalrows),wildcard_grouping='Listed *.example includes example and its subdomains for diagnosis; not a reimplementation of the original labeler.',purpose='Post-hoc label-family mix audit only. Official patterns, no raw SNI exported, no model input.'),indent=2))
print('complete',len(rows),len(evalrows))
