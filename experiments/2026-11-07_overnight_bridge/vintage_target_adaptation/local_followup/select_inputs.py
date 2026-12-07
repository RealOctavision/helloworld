"""Build the already observed W47 strict panel, apply the W44 exposure audit, and strip labels in shared inputs."""
import sys
from pathlib import Path
K=Path(__file__).resolve().parent
sys.path.insert(0,str(K.parent))
from vintage_utils import *
from datetime import datetime,timezone

def main():
    check();earlier=load(W/'lock.json');pf=load(C/'fit_receipt.json')
    ref_paths=[W/'design.npz',W/'masks.npz',SOURCE,C/'purchase_rows.npz',C/'fit_receipt.json',C/'fitted_rules.npz',
        C/'score_receipt.json',K/'PROTOCOL.md',MIX/'classes.json']
    ref_paths += [ckpt(r,s) for r in ['champion','expanded_KD'] for s in [301,302]]
    hashes={str(p.relative_to(ROOT)):sha(p) for p in ref_paths}
    assert hashes[str(SOURCE.relative_to(ROOT))]==earlier['files'][str(SOURCE.relative_to(ROOT))]
    assert sha(W/'masks.npz')==load(W/'exposure.json')['mask_sha256']
    assert sha(W/'design.npz')==load(W/'design.json')['design_sha256']
    assert sha(C/'fitted_rules.npz')==pf['files']['fitted_rules.npz']
    assert sha(C/'purchase_rows.npz')==load(C/'purchase_selection.json')['x_id_rank_row_sha']
    with np.load(W/'design.npz') as d,np.load(W/'masks.npz') as m,np.load(SOURCE) as src,np.load(C/'purchase_rows.npz') as p:
        np.testing.assert_equal(d['id'],src['source_id']);np.testing.assert_equal(d['id'],m['id'])
        ix=np.flatnonzero(m['strict']&(d['y20']>=0));assert len(ix)==100434
        X=canonical(src['X'][ix]);ids=d['id'][ix]
        by_id=np.isin(ids,p['id']);by_ppi=contains(keys(X),np.unique(keys(p['X'])))
        keep=~(by_id|by_ppi)
        out=K/'target_rows.npz'
        save(out,id=ids[keep],row=ix[keep],X=X[keep])
    dump(K/'target_selection.json',dict(utc=datetime.now(timezone.utc).isoformat(),registered_sources=hashes,
        x_id_rank_row_sha=sha(out),source_strict=100434,shared_id=int(by_id.sum()),
        shared_ppi=int(by_ppi.sum()),n=int(keep.sum()),same_source_release='CESNET-QUIC22',
        date='W47 2022-11-21..27; retrospectively observed',labels_in_shared_npz=False))
    print('Historical panel ready',int(keep.sum()),flush=True)
if __name__=='__main__':main()
