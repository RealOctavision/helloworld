"""Freeze January training, February validation, and separate future tests."""
import csv
import hashlib
import json
from pathlib import Path
import shutil
import sys
import zipfile
import numpy as np

HERE=Path(__file__).resolve().parent;MAIN=HERE.parent;ROOT=MAIN.parents[1]
OLD=MAIN.parent/'2026-10-30_midterm_restart'
sys.path.insert(0,str(OLD))
from data import canonical,curate,sample_per_class,contains,exact_keys,digest,write_json,save_npz


def non_time_keys(x):
    return np.ascontiguousarray(x[:,1:],dtype='<i4').reshape(len(x),60).view('V240').ravel()


def main():
    bundle=HERE/'bundle';bundle.mkdir(exist_ok=False)
    tests=HERE/'tests';tests.mkdir();sources=HERE/'sources';sources.mkdir()
    cfg=json.loads((MAIN/'cnn_bundle/protocol.json').read_text())
    old=json.loads((OLD/'prepared/manifest.json').read_text())
    split=json.loads((MAIN/'prepared/manifest.json').read_text())
    cohort=old['cohorts']['google_included20'];classes=cfg['classes']
    assert classes==cohort['classes'];codes=cohort['codes']
    cache=ROOT/split['cache']
    for name in ['meta.npy','ppi.npy']:
        assert digest(cache/name)==old['cache_sha256'][name]
    meta=np.load(cache/'meta.npy',mmap_mode='r');ppi=np.load(cache/'ppi.npy',mmap_mode='r')
    mapping=np.full(256,-1,dtype='i4');mapping[codes]=np.arange(20)
    janrows=np.flatnonzero((meta['month']==split['month_code_order'].index('202501'))&np.isin(meta['app'],codes))
    curpath=OLD/'prepared/google_included20/january_curation.npz'
    assert digest(curpath)==old['artifacts']['google_included20/january_curation.npz']
    with np.load(curpath) as z:
        assert np.array_equal(np.sort(meta['id'][janrows]),z['id'])
        kept_ids=z['id'][z['kept']];assert not z['conflicting'][z['kept']].any()
    janrows=janrows[np.isin(meta['id'][janrows],kept_ids)];jy=mapping[meta['app'][janrows]]
    counts=np.bincount(jy,minlength=20);assert counts.tolist()==list(cohort['january_curation']['retained_per_class'].values())
    assert counts.min()>=1000 and np.all(meta['day'][janrows]//100==202501)
    febrows=np.flatnonzero((meta['month']==split['month_code_order'].index('202502'))&np.isin(meta['app'],codes))
    fx=canonical(ppi[febrows].transpose(0,2,1));fy=mapping[meta['app'][febrows]]
    keep,_,feb_curation=curate(fx,fy,meta['id'][febrows])
    clean_counts=np.bincount(fy[keep],minlength=20);assert clean_counts.min()>=200
    vi,_=sample_per_class(fy[keep],200,20261115,require_full=True);vi=keep[vi]
    val=dict(X=fx[vi],y=fy[vi],id=meta['id'][febrows[vi]])
    assert np.all(meta['day'][febrows[vi]]//100==202502)
    save_npz(bundle/'validation.npz',**val);del fx,fy,keep
    trains={};train_records={}
    for seed in [701,702]:
        ii,_=sample_per_class(jy,1000,seed,require_full=True);rows=janrows[ii]
        train=dict(X=canonical(ppi[rows].transpose(0,2,1)),y=jy[ii],id=meta['id'][rows])
        assert len(np.unique(exact_keys(train['X'])))==20000
        assert not np.intersect1d(train['id'],val['id']).size
        save_npz(bundle/f'train_s{seed}.npz',**train);trains[seed]=train
        train_records[str(seed)]=dict(rows=20000,per_class=np.bincount(train['y'],minlength=20).tolist(),
            month='202501',validation_exact3_overlap=int(contains(exact_keys(val['X']),exact_keys(train['X'])).sum()),
            validation_size_dir_overlap=int(contains(non_time_keys(val['X']),non_time_keys(train['X'])).sum()))
    with (HERE/'service_support.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['service','january_unique_clean','february_unique_clean','train_per_seed','validation'])
        w.writerows((name,int(a),int(b),1000,200) for name,a,b in zip(classes,counts,clean_counts))
    common_keys=np.unique(np.concatenate([non_time_keys(val['X'])]+[non_time_keys(t['X']) for t in trains.values()]))
    test_records={};test_ids=[]
    for month in ['202504','202505']:
        name=f'google_included20/evaluation_{month}.npz';src=OLD/'prepared'/name
        assert digest(src)==old['artifacts'][name]
        with np.load(src) as z:
            assert np.all(z['day']//100==int(month));test={k:z[k] for k in ['X','id','y']}
        assert np.isfinite(test['X']).all() and test['X'].shape[1:]==(3,30)
        assert len(np.unique(test['id']))==len(test['id'])
        for ids in [val['id'],*[t['id'] for t in trains.values()],*test_ids]:assert not np.intersect1d(test['id'],ids).size
        test_ids.append(test['id'])
        test['common_size_dir_unseen']=~contains(non_time_keys(test['X']),common_keys)
        record=dict(rows=len(test['id']),per_class=np.bincount(test['y'],minlength=20).tolist(),
            source_sha256=digest(src),common_size_dir_unseen_rows=int(test['common_size_dir_unseen'].sum()),
            common_size_dir_unseen_per_class=np.bincount(test['y'][test['common_size_dir_unseen']],minlength=20).tolist(),
            validation_exact3_overlap=int(contains(exact_keys(test['X']),exact_keys(val['X'])).sum()),
            train_exact3_overlap={str(seed):int(contains(exact_keys(test['X']),exact_keys(t['X'])).sum()) for seed,t in trains.items()})
        save_npz(tests/f'test_{month}.npz',**test);test_records[month]=record
    shutil.copyfile(MAIN/'cnn_bundle/public_checkpoint.pth',bundle/'public_checkpoint.pth')
    assert digest(bundle/'public_checkpoint.pth')==cfg['artifacts']['public_checkpoint.pth']
    shutil.copyfile(MAIN/'cnn_comparison.py',sources/'cnn_comparison.py')
    assert digest(sources/'cnn_comparison.py')==cfg['runner_sha256']
    shutil.copyfile(MAIN/'cnn_label_curve/run.py',HERE/'fixed_schedule.py')
    shutil.copyfile(MAIN/'cnn_label_curve/colab_lr_multipliers.npy',HERE/'colab_lr_multipliers.npy')
    schedule=json.loads((MAIN/'cnn_label_curve/protocol.json').read_text())
    protocol=dict(classes=classes,seeds=[701,702],arms=['no_ipt','with_ipt'],train_per_class=1000,validation_per_class=200,
        months=dict(train='202501',validation='202502',test=['202504','202505']),
        parameters=695593,updates=15650,examples_seen=2000000,warmup_updates=1565,validation_interval_updates=313,
        validation_checks=50,data_passes=100,optimizer='AdamW',lr=cfg['lr'],weight_decay=cfg['weight_decay'],
        batch_schedule='Two independently shuffled full 20000-row passes per 40000-row block; 312x128 + 64 per block; 50 blocks',
        schedules={str(s):schedule['schedules'][f'1000_s{s}'] for s in [701,702]},
        initial_hashes={str(s):schedule['reference'][str(s)]['initial_state_sha256'] for s in [701,702]},
        environment=schedule['reference_environment'],precision=cfg['precision'],bn=cfg['bn'],pooling=cfg['pooling'],
        selection='February validation Macro-F1, lower CE, earlier update; no early termination',
        primary_test='All April/May rows with original class frequencies, duplicates/conflicts retained; monthly and pooled metrics',
        secondary_test='Common subset whose SIZE/DIR representation occurs in neither January training seed nor February validation; same mask for both arms',
        test_gate='Test archives remain local until all four models are selected and their SHA256 hashes frozen',
        curation='January-only existing verified exact3 curation; February-only fresh exact3 curation and 200/class sample seed20261115; no future-label training curation',
        january_curation=cohort['january_curation'],february_curation=feb_curation,training=train_records,tests=test_records,
        source_hashes=old['cache_sha256'],january_curation_sha256=digest(curpath),
        train_artifacts={p.name:digest(p) for p in sorted(bundle.iterdir())},
        test_artifacts={p.name:digest(p) for p in sorted(tests.iterdir())},
        prior_exposure='Same historical corpus previously used in preliminary and random-split development; future months are held out from these temporal fits, not previously unseen to the whole study')
    write_json(HERE/'data_protocol.json',protocol)
    print(json.dumps(dict(status='prepared',minimum_january_unique=int(counts.min()),january_support=cohort['january_curation']['retained_per_class'],
        february_minimum_clean=int(clean_counts.min()),training_rows_per_seed=20000,validation_rows=4000,
        tests={m:r['rows'] for m,r in test_records.items()}),ensure_ascii=False),flush=True)


if __name__=='__main__':main()
