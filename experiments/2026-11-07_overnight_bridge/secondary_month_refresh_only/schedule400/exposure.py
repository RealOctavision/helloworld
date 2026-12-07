"""Check exact ID/PPI matches against actual historical fitting/selection banks without their labels."""
from study import *

def run():
    _,paid_ids,paid_keys=prior_data()
    paid={}
    for salt in SALTS:
        for pol in POLICIES:
            with np.load(HERE/f'paid_{pol}_{salt}.npz') as z:paid[pol,salt]=(z['id'],z['ppi_key'])
    hist=c.SOURCE_MANIFEST.parent
    meta=c.read(c.SOURCE_MANIFEST)
    for f in ('expanded/X.npy','expanded/id.npy'):
        assert c.sha(hist/f)==meta['files'][f]
    bank=c.ROOT/'side_experiments/2026-11-05_all_services/benchmark/data'
    idxfile=c.ROOT/'side_experiments/2026-11-06_drift_followup/students/train_indices.npy'
    old=c.read(c.ROOT/'side_experiments/2026-11-06_specificity53/students/training_s501.json')
    assert c.sha(idxfile)==old['history_index_sha'] and c.sha(bank/'val_202503.npz')==old['march_sha']
    train=np.load(idxfile)
    x=np.load(hist/'expanded/X.npy',mmap_mode='r');ids=np.load(hist/'expanded/id.npy',mmap_mode='r')
    hits={};sources={}
    def record(name,a,k):
        hits[name]=(np.intersect1d(paid_ids,a),np.intersect1d(paid_keys,k))
        sources[name]=len(a)
    matches=[]
    for lo in range(0,len(x),8192):
        keys=c.ppi_keys(x[lo:lo+8192])
        sel=np.isin(keys,paid_keys)
        matches.append(keys[sel])
    record('entire_historical_M_fit_candidates',ids,np.unique(np.concatenate(matches)))
    record('actual_student_7month_training_support',ids[train],c.ppi_keys(x[train]))
    for month in (202409,202411,202503):
        with np.load(bank/f'val_{month}.npz') as z:
            record('march_extra_fit' if month==202503 else f'selection_{month}',z['id'],c.ppi_keys(z['X']))
    rows=[]
    for name,(hi,hk) in hits.items():
        for (pol,salt),(a,k) in paid.items():
            rows.append(dict(bank=name,policy=pol,salt=salt,source_rows=sources[name],paid_rows=400,
                             paid_matching_id=int(np.isin(a,hi).sum()),paid_matching_canonical_input=int(np.isin(k,hk).sum()),
                             unique_matching_canonical_input=len(np.intersect1d(k,hk))))
    csv('previous_exposure.csv',rows)
    write('exposure.json',dict(utc=c.stamp(),files_sha=c.sha(HERE/'previous_exposure.csv'),
                                paid=c.sha(HERE/'purchases.json'),source_bank=c.sha(c.SOURCE_MANIFEST),student_indices=c.sha(idxfile),
                                previous_training_support=old,sources=sources,unique_ids=len(paid_ids),unique_ppis=len(paid_keys),
                                by_bank={name:{'unique_paid_IDs':len(a),'unique_paid_PPI':len(k)} for name,(a,k) in hits.items()}))

if __name__=='__main__':run()
