"""Compare every canonical input with the original proposal's independent implementation."""
from pathlib import Path
import sys

import numpy as np

from replay import HERE, MONTHS, PREP, file_sha, locked, prefix, write_json

ROOT = HERE.parents[3]
REF = ROOT / "research/2026-09-22_plan_support/checks/check_teacher.py"
sys.path.insert(0,str(REF.parent))
from check_teacher import observation_window

p=locked()
records=[]
for month in MONTHS:
    path=PREP/f"evaluation_{month}.npz"
    assert p["source_sha256"][month]==file_sha(path)
    with np.load(path) as d:
        x=d["X"]
    size_zero=int(((x[:,1]!=0)&(x[:,2]<=0)).sum())
    assert size_zero==0
    for start in range(0,len(x),1024):
        chunk=x[start:start+1024]
        a,_,_=prefix(chunk)
        b=observation_window(chunk)
        assert np.array_equal(a,b)
    records.append(dict(month=month,rows=len(x),shape=list(x.shape),rows_matching_original_implementation=len(x),
        observed_ipt_cap_hits=int((x[:,0]==65000).sum()),nonpositive_payload_at_valid_packets=size_zero))
write_json(HERE/"input_verification.json",dict(reference=str(REF.relative_to(ROOT)),
    reference_sha256=file_sha(REF),verified=records))
