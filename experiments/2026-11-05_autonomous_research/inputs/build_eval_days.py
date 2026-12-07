"""Join frozen Google20 query IDs to audited source-table days; no model inference."""
from pathlib import Path
import json,hashlib
import numpy as np
OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[2]
def sha(p):
 with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
audit=ROOT/'experiments/2026-10-28_data_audit';m=json.loads((audit/'manifest.json').read_text());meta=np.load(audit/'meta.npy',mmap_mode='r')[:m['selected_valid_rows']]
order=np.argsort(meta['id']);ids=meta['id'][order];rows=[]
for month in ['202501','202504','202505']:
 src=ROOT/f'experiments/2026-11-01_student_improvements/evaluation_inputs/google_only20_{month}.npz'
 with np.load(src,allow_pickle=False)as z:ii=z['id'].astype('i8')
 pos=np.searchsorted(ids,ii);assert np.array_equal(ids[pos],ii)
 day=meta['day'][order[pos]].astype('i4');dst=OUT/f'evaluation_{month}_days.npz'
 if dst.exists():
  with np.load(dst,allow_pickle=False)as d:assert np.array_equal(d['id'],ii)and np.array_equal(d['day'],day)
 else:np.savez_compressed(dst,id=ii,day=day,month=np.full(len(ii),int(month),dtype='i4'))
 rows.append(dict(path=dst.name,sha256=sha(dst),rows=len(ii),source=str(src.relative_to(ROOT)),source_sha256=sha(src),day_counts={str(k):int(v)for k,v in zip(*np.unique(day,return_counts=True))}))
(OUT/'evaluation_days_manifest.json').write_text(json.dumps(dict(source_meta_sha256=sha(audit/'meta.npy'),code_sha256=sha(Path(__file__)),artifacts=rows,note='Original source table local-day labels, not inferred UTC dates. ID order equals frozen prediction source.'),indent=2)+'\n')
print(json.dumps(rows))
