from pathlib import Path
import tarfile,json,hashlib
import numpy as np
HERE=Path(__file__).resolve().parent
files=[]
for folder in ['large','data']:
    p=HERE/folder
    assert (p/'flowstats_manifest.json').exists()
    a=np.load(p/'flowstats37.npy',mmap_mode='r')
    assert len(a)==len(np.load(p/'id.npy',mmap_mode='r')) and np.isfinite(a).all()
    files += [p/'flowstats37.npy',p/'flowstats_manifest.json']
files += [HERE/name for name in ['flow_core.py','flow_train.py','flow_evaluate.py','flow_calibrate_full.py','run_flow_campaign.py','PROTOCOL.md']]
bundle=HERE/'flow_training_bundle.tar.gz'
with tarfile.open(bundle,'w:gz',compresslevel=2) as t:
    for p in files:t.add(p,arcname=str(p.relative_to(HERE)))
receipt=dict(files=[str(p.relative_to(HERE)) for p in files],bytes=bundle.stat().st_size,
    sha256=hashlib.file_digest(bundle.open('rb'),'sha256').hexdigest(),test_included=False,
    scope='whole exported flow counters, size/IPT histograms and duration, aligned to existing train/calibration/selection rows')
(HERE/'flow_upload_manifest.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps(receipt),flush=True)
