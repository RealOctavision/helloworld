"""Native two-day source-column validation using the existing PyTables environment."""
from pathlib import Path
import json,hashlib,numpy as np,tables
OUT=Path(__file__).resolve().parent;HERE=OUT.parent;ROOT=HERE.parents[1]
def read(p):return json.loads(p.read_text())
def sha(p):
 with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
p=read(OUT/'protocol.json');r=read(OUT/'prior_counts.json');meta=np.load(ROOT/'experiments/2026-10-28_data_audit/meta.npy',mmap_mode='r');cfg=read(ROOT/'experiments/2026-10-30_midterm_restart/config.json')['cohorts']['google_only20']
with np.load(OUT/'past_source_rows.npz')as d:mm=meta[d['audit_cache_row']]
checks=[]
with tables.open_file(ROOT/'research/2026-09-22_plan_support/data/CESNET-QUICEXT-25-XS.h5','r')as h:
 for day in [20250101,20250325]:
  t=h.get_node('/flows/D'+str(day));ids=t.col('ID');last=t.col('TIME_LAST');order=np.argsort(ids);qmeta=meta[(meta['day']==day)&np.isin(meta['app'],cfg['codes'])];pos=np.searchsorted(ids[order],qmeta['id']);assert np.array_equal(ids[order][pos],qmeta['id']);native=last[order][pos];validpast=native<p['prior']['cutoff_unix'];actual=mm['id'][mm['day']==day];assert np.array_equal(np.sort(qmeta['id'][validpast]),np.sort(actual));checks.append(dict(day=day,all_audited_valid_target_rows=len(qmeta),included_past_valid_rows=int(validpast.sum()),complete_native_cutoff_join_match=True))
result=dict(passed=True,prior_counts_sha256=sha(OUT/'prior_counts.json'),source_meta_sha256=sha(ROOT/'experiments/2026-10-28_data_audit/meta.npy'),native_boundary_day_checks=checks,code_sha256=sha(Path(__file__)))
(OUT/'native_verification.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
