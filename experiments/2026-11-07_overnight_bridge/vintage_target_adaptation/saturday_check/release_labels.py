"""Read no APP. Verify every prediction array and independently open the one-time handoff to a separate scorer."""
from pathlib import Path
import sys,hashlib
from datetime import datetime,timezone
K=Path(__file__).resolve().parent;sys.path.insert(0,str(K.parent))
from vintage_utils import *
def main():
    w=load(K/'weights_lock.json');s=load(K/'target_selection.json');r=load(K/'all_predictions_lock.json');src=load(K/'SAT_source.json')
    h=load(K/'published_hours.json');assert h['rows']==s['total_rows'] and h['target_date_present_hours']==[f'{i:02}' for i in range(23)]
    assert r['weights_lock']==s['weights']==sha(K/'weights_lock.json') and r['input_sha']==s['x_id_rank_row_sha']==sha(K/'target_rows.npz')
    assert r['selection']==sha(K/'target_selection.json') and r['file_sha']==sha(K/'all_predictions.npz') and r['program']==sha(K/'infer_all.py')
    assert w['frozen_utc']<s['utc']<r['frozen_utc'] and w['ABC_freeze']<w['frozen_utc'] and w['preservation_freeze']<w['frozen_utc']
    assert sha(K/f'flows-20221112.csv.gz')==src['gzip_sha256'] and sha(K/'SAT.range')==src['range_sha256']
    for p,d in w['files'].items():assert sha(ROOT/p)==d
    for p,d in r['model_hashes'].items():assert sha(ROOT/p)==d
    with np.load(K/'target_rows.npz') as a,np.load(K/'all_predictions.npz') as out:
        ids=a['id'];np.testing.assert_array_equal(ids,out['id'])
        assert len(ids)==np.unique(ids).size==100000 and not {'y','app','APP','truth'}.intersection(a.files)
        cols={f'{n}_s{seed}' for seed in w['seeds'] for n in w['models']}
        assert set(out.files)==cols|{'id'} and len(cols)==22
        assert set(r['columns'])==set(out.files)
        for name in out.files:
            assert hashlib.sha256(np.ascontiguousarray(out[name]).view('u1')).hexdigest()==r['columns'][name]
        assert r['ids_sha']==r['columns']['id']
        for n in cols:
            aa=out[n];assert aa.dtype==np.uint8 and aa.shape==(100000,) and np.all(aa<20)
        counts=np.bincount(a['hour'],minlength=24);assert counts.sum()==100000 and counts[-1]==0
        np.testing.assert_array_equal(counts,np.array(s['per_hour']))
    gate=K/'handoff_ready.json'
    if gate.exists():assert load(gate)['predictions_lock']==sha(K/'all_predictions_lock.json');return
    assert not (K/'target_labels.npz').exists()
    dump(gate,dict(utc=datetime.now(timezone.utc).isoformat(),frozen_columns=22,rows=100000,selection=sha(K/'target_selection.json'),
        source=sha(K/'SAT_source.json'),predictions_lock=sha(K/'all_predictions_lock.json'),npz=sha(K/'all_predictions.npz'),
        weight_lock=sha(K/'weights_lock.json'),labels_seen=0,handler='independent_score only after notice'))
    print('All published preconditions verified; controlled handoff',flush=True)
if __name__=='__main__':main()
