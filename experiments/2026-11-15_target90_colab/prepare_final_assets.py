"""Prepare test transport and old baselines locally; do not score or upload yet."""
from pathlib import Path
import numpy as np,json,hashlib,shutil,tarfile
HERE=Path(__file__).resolve().parent;OLD=HERE.parent/'2026-11-15_overnight53_local'
cohorts={}
for name,interpretation in [
    ('confirmation','M fixed hash-test rows absent by ID from XS; same corpus, not external-site validation'),
    ('xs_reference','Unchanged previously reported XS test; repeated-use regression reference')]:
    folder=HERE/name
    assert (folder/'flowstats_manifest.json').exists()
    keys=['X','y','id','month','day','group_hash','flowstats37']
    hashes={k:hashlib.file_digest((folder/f'{k}.npy').open('rb'),'sha256').hexdigest() for k in keys}
    cohorts[name]=dict(folder=name,manifest_sha256=hashlib.file_digest((folder/'manifest.json').open('rb'),'sha256').hexdigest(),
        array_sha256=hashes,interpretation=interpretation)
for track in ['no_ipt','with_ipt','single_no_ipt','single_with_ipt']:
    out=HERE/'references'/track;out.mkdir(parents=True,exist_ok=True)
    for filename in ['model.pt','bias.json']:
        shutil.copy2(OLD/'model_bundle'/track/filename,out/filename)
(HERE/'prepared_cohorts.json').write_text(json.dumps(cohorts,indent=2)+'\n')
# Test data remains local until models and decisions are frozen.
bundle=HERE/'test_bundle.tar.gz'
with tarfile.open(bundle,'w:gz',compresslevel=2) as t:
    for name in cohorts:
        for p in (HERE/name).iterdir():
            if p.is_file() and p.suffix in ['.npy','.json']:t.add(p,arcname=str(p.relative_to(HERE)))
    for p in (HERE/'references').rglob('*'):
        if p.is_file():t.add(p,arcname=str(p.relative_to(HERE)))
receipt=dict(bytes=bundle.stat().st_size,sha256=hashlib.file_digest(bundle.open('rb'),'sha256').hexdigest(),
    cohorts=cohorts,test_scored=False,test_uploaded=False)
(HERE/'test_transport_manifest.json').write_text(json.dumps(receipt,indent=2)+'\n')
print('TEST_ASSETS_PREPARED_LOCALLY',receipt['bytes'],receipt['sha256'],flush=True)
