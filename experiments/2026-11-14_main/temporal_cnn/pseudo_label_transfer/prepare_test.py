"""Package May only after the four final trained checkpoints are frozen locally."""
from pathlib import Path
import hashlib,json,zipfile
from datetime import datetime,timezone
import numpy as np
H=Path(__file__).resolve().parent;C=H.parent
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def dump(p,v):p.write_text(json.dumps(v,indent=2)+'\n')
def rows(x):
    x=np.ascontiguousarray(x,dtype=np.float32)
    return x.reshape(len(x),-1).view(np.dtype((np.void,x[0].nbytes))).ravel()
def main():
    p=json.loads((H/'protocol.json').read_text());sel=json.loads((H/'training/selection.json').read_text())
    r=json.loads((H/'training/results.json').read_text())
    assert sel['status']=='fixed_final_updates_before_may_upload' and r['status']=='complete' and len(r['results'])==4
    assert sel['protocol_sha256']==sha(H/'protocol.json')
    for name,v in sel['models'].items():assert v['updates']==11850 and sha(H/'training'/name/'final.pt')==v['sha256']
    for seed in [701,702]:
        pair=[x for x in r['results'] if x['seed']==seed];assert len(pair)==2
        for k in ['initial_state_sha256','batch_order_sha256','updates','source_examples_seen','april_examples_seen']:assert pair[0][k]==pair[1][k]
        for x in pair:assert x['bn_running_statistics_unchanged'] and x['april_examples_seen']==758388
    # No May input is opened until the above training completion checks pass.
    original=C/'tests/test_202505.npz';assert sha(original)==p['original_test_sha256']
    test=dict(np.load(original));april=np.load(H/'bundle/april_inputs.npz')
    assert len(test['id'])==365258 and not np.intersect1d(april['id'],test['id']).size
    keys=np.unique(rows(april['X']));maykeys=rows(test['X']);ix=np.searchsorted(keys,maykeys)
    found=(ix<len(keys)) & (keys[np.minimum(ix,len(keys)-1)]==maykeys)
    O=H/'tests';O.mkdir(exist_ok=False)
    np.savez_compressed(O/'may.npz',X=test['X'],y=test['y'],id=test['id'],common_size_dir_unseen=test['common_size_dir_unseen'],april_exact_unseen=~found)
    manifest=dict(created_utc=datetime.now(timezone.utc).isoformat(),sha256=sha(O/'may.npz'),source_sha256=sha(original),selection_sha256=sha(H/'training/selection.json'),
        rows=len(found),april_exact_overlap=int(found.sum()),april_exact_unseen=int((~found).sum()),common_size_dir_unseen=int(test['common_size_dir_unseen'].sum()))
    dump(O/'manifest.json',manifest)
    with zipfile.ZipFile(H/'test_upload.zip','w',zipfile.ZIP_DEFLATED) as z:
        for f in sorted(O.iterdir()):z.write(f,f.relative_to(H))
    manifest['archive_sha256']=sha(H/'test_upload.zip');dump(H/'test_transfer.json',manifest);print(json.dumps(manifest),flush=True)
if __name__=='__main__':main()
