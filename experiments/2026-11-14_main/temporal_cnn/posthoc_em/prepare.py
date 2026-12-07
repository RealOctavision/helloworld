"""Freeze the requested post-hoc comparison and join observable metadata by ID."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib, json, sys
import numpy as np
import tables

H=Path(__file__).resolve().parent; C=H.parent; ROOT=C.parents[2]
OLD=ROOT/'experiments/2026-10-30_midterm_restart'
A=ROOT/'experiments/2026-11-15_signature_groups/adapt.py'
sys.path.insert(0,str(OLD))
from data import canonical

def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def main():
    original=json.loads((C/'protocol.json').read_text()); selection=json.loads((C/'training/selection.json').read_text())
    assert selection['protocol_sha256']==sha(C/'protocol.json')
    assert original['train_per_class']==1000 and original['seeds']==[701,702]
    inputs={}
    for name,value in original['train_artifacts'].items():
        path=C/'bundle'/name;assert sha(path)==value;inputs[str(path.relative_to(ROOT))]=value
    for name,value in original['test_artifacts'].items():
        path=C/'tests'/name;assert sha(path)==value;inputs[str(path.relative_to(ROOT))]=value
    for name,record in selection['models'].items():
        path=C/'training'/name/'best.pt';assert sha(path)==record['best_sha256'];inputs[str(path.relative_to(ROOT))]=record['best_sha256']
        path=C/'training'/name/'validation_predictions.npz';inputs[str(path.relative_to(ROOT))]=sha(path)
        for month in original['months']['test']:
            path=C/'evaluation'/f'{name}_{month}_predictions.npz';inputs[str(path.relative_to(ROOT))]=sha(path)
    for path in [C/'protocol.json',C/'training/selection.json',C/'sources/cnn_comparison.py',A]:inputs[str(path.relative_to(ROOT))]=sha(path)
    cfg=json.loads((OLD/'config.json').read_text());source=ROOT/cfg['source']
    protocol=dict(created_utc=datetime.now(timezone.utc).isoformat(),new_training=False,
        primary_arm='with_ipt',secondary_arm='no_ipt',seeds=[701,702],months=['202504','202505'],
        train_month='202501',validation_month='202502',train_per_class=1000,validation_rows=4000,
        base_predictions='Each individual checkpoint separately; no new ensemble or model selection',
        calibration='One positive scalar temperature per checkpoint; original 60 log-spaced candidates 0.3..5; fit only on saved February validation logits and labels',
        methods=['unadapted','global_month','group_month','global_day','group_day'],alpha=10.0,iters=30,
        group='Original adapt.groups: server DIR<0, QUIC_PACKETS&31 nonzero, first 12 matching sizes inside original 30 positions, zero padding',
        daily='Within each existing monthly population, split TIME_FIRST into UTC epoch-day bins; includes partial boundary days; batch/transductive, not causal streaming',
        pooled='Sum April and May confusion matrices after separate monthly/daily adaptation; never adapt across the two months jointly',
        inference='Local MPS FP32, parameters and BN buffers unchanged; save full FP32 logits',
        reporting='Per seed, two-seed mean, accuracy, macro F1, per-class P/R/F1, daily results; no seed t-test with n=2',
        source=dict(path=cfg['source'],previously_recorded_sha256=cfg['source_sha256'],size=source.stat().st_size,mtime_ns=source.stat().st_mtime_ns,full_hdf_hash_recomputed=False),
        input_hashes=inputs,code_hashes={p.name:sha(p) for p in sorted(H.glob('*.py'))},
        caveat='Post-hoc analysis on already-inspected April/May, not a fresh external confirmation')
    assert not (H/'protocol.json').exists(), 'Preserve an existing protocol'
    (H/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    (H/'metadata').mkdir(exist_ok=True);meta_report={}
    with tables.open_file(source,'r') as f:
        for month in protocol['months']:
            test=dict(np.load(C/f'tests/test_{month}.npz'));order=np.argsort(test['id']);sorted_ids=test['id'][order]
            assert len(np.unique(sorted_ids))==len(sorted_ids)
            qp=np.empty((len(sorted_ids),30),np.uint8);day=np.empty(len(sorted_ids),np.int32);seen=np.zeros(len(sorted_ids),bool)
            for node in sorted(f.root.flows._f_iter_nodes(),key=lambda n:n.name):
                if node.name[1:7]!=month:continue
                ids=node.col('ID');pos=np.searchsorted(sorted_ids,ids);hit=(pos<len(sorted_ids))&(sorted_ids[np.minimum(pos,len(sorted_ids)-1)]==ids)
                ix=np.flatnonzero(hit)
                if not len(ix):continue
                dest=order[pos[ix]];assert not seen[dest].any()
                x=canonical(node.read_coordinates(ix,field='PPI'));assert np.array_equal(x,test['X'][dest])
                bits=node.read_coordinates(ix,field='QUIC_PACKETS');assert bits.min()>=0 and bits.max()<=255
                qp[dest]=bits;day[dest]=(node.read_coordinates(ix,field='TIME_FIRST')//86400).astype(np.int32);seen[dest]=True
            assert seen.all(), (month,int(seen.sum()))
            path=H/f'metadata/{month}.npz';np.savez_compressed(path,id=test['id'],qp=qp,day=day)
            dates,counts=np.unique(day,return_counts=True)
            meta_report[month]=dict(rows=len(day),source_ids_unique=True,all_ppi_exactly_matched=True,
                epoch_days=dates.tolist(),rows_per_day=counts.tolist(),sha256=sha(path))
            (H/'metadata_manifest.json').write_text(json.dumps(meta_report,indent=2)+'\n');print(month,meta_report[month],flush=True)

if __name__=='__main__':main()
