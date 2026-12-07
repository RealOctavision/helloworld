"""Whole-flow statistics for the calibration and selection rows (not used by any existing model).

Rows of overnight53/data/*.npy follow the HDF5 table order; verified here through the ID column.
Run with the data venv: research/2026-09-22_plan_support/data/.venv/bin/python -I extract_flowstats.py
"""
import numpy as np,tables
from pathlib import Path
OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[1];DATA=OUT.parent/'2026-11-15_overnight53_local/data'
ids=np.load(DATA/'id.npy',mmap_mode='r');need=np.zeros(len(ids),bool)
for k in ['calibration_indices','selection_indices']:need[np.load(DATA/f'{k}.npy')]=True
cols=['BYTES','BYTES_REV','PACKETS','PACKETS_REV','DURATION','PPI_ROUNDTRIPS','PHIST_SRC_SIZES','PHIST_DST_SIZES','PHIST_SRC_IPT','PHIST_DST_IPT']
h=tables.open_file(ROOT/'research/2026-09-22_plan_support/data/CESNET-QUICEXT-25-XS.h5');parts=[];start=0
for t in sorted(h.root.flows,key=lambda t:t.name):
    n=t.nrows;m=need[start:start+n]
    assert np.array_equal(t.col('ID').astype('i8'),np.asarray(ids[start:start+n])),t.name
    if m.any():
        a=t.read();parts.append(np.column_stack([a[c][m].reshape(m.sum(),-1).astype('f4') for c in cols]))
    start+=n
h.close();assert start==len(ids)
F=np.concatenate(parts);np.save(OUT/'flowstats_rows.npy',np.flatnonzero(need));np.save(OUT/'flowstats.npy',F);print(F.shape,'columns',cols)
