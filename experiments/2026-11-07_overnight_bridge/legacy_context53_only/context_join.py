"""Rejoin only the selected April rows; keep endpoint tokens solely in memory."""
from pathlib import Path
import hashlib
import sys
import numpy as np
from packet_teacher import HERE, STUDY, ROOT, LEGACY, sha, read, write

sys.path.insert(0, str(STUDY/'unseen_april'))
import extract_april
sys.path.insert(0, str(LEGACY/'network_context'))
from deploy_guard import make_filter

H = 15
def run():
    hist = LEGACY/'network_context'
    frozen = hist/'guard_frozen.json'
    compact = read(hist/'compact_guard.json')
    assert sha(hist/'compact_guard.json')=='976c1302ded2aabf8c2c12d492ba32d7c78e4d3b9fce6d76b8bc0d11cb990e8b'
    assert sha(frozen)==compact['frozen_sha256']=='dc65e44fcb8d763944bb1bb3c1c41460731a5527bd0c30c7a8044329a0682ede'
    assert read(frozen)['recipe']==dict(minimum=500,negative='zero',rivals='all',rescue=0)
    for file,digest in read(frozen)['source_files'].items():
        assert sha(ROOT/file)==digest,file
    assert sha(hist/'veto_tokens.npy')==compact['token_sha256']
    assert sha(hist/'deploy_guard.py')==compact['predictor_sha256']
    with np.load(hist/'counts.npz') as z:
        past=z['DST_IP']; table=z['DST_IP_count']; h=table[:,H]; total=table.sum(1)
    veto_tokens=np.load(hist/'veto_tokens.npy')
    np.testing.assert_array_equal(veto_tokens,past[(h==0)&(total>=500)&(past!=b'')])
    assert len(veto_tokens)==433
    source=STUDY/'unseen_april'
    sample=read(source/'sample.json')
    assert sample['sample']==sha(source/'s_202504.npz') and sample['dataset_source']==sha(source/'source.json')
    days=read(source/'source.json')['days']
    with np.load(source/'s_202504.npz') as z:d={k:z[k] for k in ('id','y','day','table','row','X','weight')}
    assert len(d['id'])==len(np.unique(d['id']))==163441 and (d['y']==H).sum()==87
    xids=hashlib.sha256(d['id'].tobytes()).hexdigest()
    q_by_seed={}
    for seed in (501,502):
        f=HERE/f'ppi_s{seed}.npy'; rec=read(HERE/f'ppi_s{seed}.json')
        assert sha(f)==rec['hash'] and rec['ids']==xids
        q_by_seed[seed]=np.load(f,mmap_mode='r')
    dtype,ts=extract_april.prior.schema()
    seen=np.zeros(len(d['id']),bool)
    flags={name:np.zeros(len(seen),bool) for name in ('known','has_h_history','veto')}
    preds={k:np.empty(len(seen),dtype='i2') for s in q_by_seed for k in (f'base{s}',f'guard{s}')}
    decision=make_filter()
    for number,entry in enumerate(days):
        assert ts==entry['type_sha']
        for start,a in extract_april.prior.read_day(entry,dtype):
            sel=np.flatnonzero((d['table']==number)&(d['row']>=start)&(d['row']<start+len(a)))
            if len(sel)==0:continue
            assert not seen[sel].any();seen[sel]=True
            v=a[d['row'][sel]-start]
            np.testing.assert_array_equal(v['ID'],d['id'][sel])
            np.testing.assert_array_equal(v['APP'],d['y'][sel])
            np.testing.assert_array_equal((v['TIME_FIRST']//86400).astype('i8'),d['day'][sel])
            np.testing.assert_array_equal(extract_april.sd.cur.canonical(v['PPI']),d['X'][sel])
            assert (extract_april.sd.month_codes(v['TIME_FIRST'],v['TIME_LAST'],[202504])==202504).all()
            key=v['DST_IP']; assert key.dtype==past.dtype
            idx=np.minimum(np.searchsorted(past,key),len(past)-1)
            known=(past[idx]==key)&(key!=b'')
            positive=known&(h[idx]>0)
            veto=known&(h[idx]==0)&(total[idx]>=500)
            flags['known'][sel],flags['has_h_history'][sel],flags['veto'][sel]=known,positive,veto
            for seed,qq in q_by_seed.items():
                q=qq[sel];other=q.copy();other[:,H]=-1
                rival=other.argmax(1)
                margin=np.log(q[:,H].clip(1e-30))-np.log(q[np.arange(len(q)),rival].clip(1e-30))
                base=np.where(margin>=np.log(1.5),H,rival)
                guard=decision(q,key)
                # independently check the direct train-count rule against the frozen deployment function
                np.testing.assert_array_equal(guard,np.where((base==H)&veto,rival,base))
                preds[f'base{seed}'][sel],preds[f'guard{seed}'][sel]=base,guard
    assert np.all(seen)
    dest=HERE/'joined.npz'
    np.savez_compressed(dest,id=d['id'],**flags,**preds)
    write(HERE/'join_receipt.json',dict(rows=len(seen),days=len(days),class_count=53,
          source_sha=sample['dataset_source'],s_april_sha=sample['sample'],n_original_rows_verified=int(seen.sum()),
          checked_fields=['ID','APP','TIME_FIRST UTC date','TIME_FIRST and TIME_LAST UTC month','canonical PPI'],
          sha_all_30_compressed_ranges_verified=True,stored_destination_tokens=0,
          mismatches_vs_count_rule=0,joined_sha=sha(dest),program_sha=sha(__file__),
          gate_sha=sha(frozen),veto_token_sha=compact['token_sha256'],
          original_specialist_sha=sha(LEGACY/'hangouts/specialist.py')))
    print('same-row source rejoin and compact decisions verified',len(seen),len(days),flush=True)
if __name__=='__main__':
    run()
