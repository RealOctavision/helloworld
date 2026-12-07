"""Reuse the immutable pooled split and n1000 rows; do not score tests."""
import csv
import hashlib
import json
from pathlib import Path
import shutil
import sys
import zipfile
import numpy as np

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
sys.path.insert(0,str(BASE.parent/'2026-10-30_midterm_restart'))
from data import canonical,exact_keys,contains,digest,write_json

def ah(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def load(p):
    with np.load(p) as z:return dict(z)
def sdkeys(x):
    a=np.ascontiguousarray(x[:,1:],dtype='<i4')
    return a.reshape(len(a),60).view('V240').ravel()

def main():
    prior=json.loads((BASE/'cnn_label_curve/protocol.json').read_text())
    split=json.loads((BASE/'prepared/manifest.json').read_text())
    assert digest(BASE/'prepared/manifest.json')==prior['split_manifest_sha256']
    assert digest(BASE/'prepared/label_budgets/manifest.json')==prior['label_manifest_sha256']
    for name,sha in prior['data_artifacts'].items():assert digest(BASE/'cnn_bundle'/name)==sha
    for name in ['test.npz','validation.npz','partition.npz']:
        assert digest(BASE/'prepared'/name)==split['artifacts'][name]
    cache=BASE.parent/'2026-10-28_data_audit'
    for name in ['ppi.npy','meta.npy']:
        assert digest(cache/name)==split['source_hashes'][str((cache/name).relative_to(BASE.parents[1]))]
    ppi=np.load(cache/'ppi.npy',mmap_mode='r');meta=np.load(cache/'meta.npy',mmap_mode='r')
    test=load(BASE/'prepared/test.npz');val=load(BASE/'cnn_bundle/validation.npz')
    vm=load(BASE/'prepared/validation.npz')
    assert np.array_equal(val['id'],vm['id']) and np.array_equal(val['y'],vm['y'])
    assert np.array_equal(val['X'],canonical(ppi[vm['cache_row']].transpose(0,2,1)))
    partition=load(BASE/'prepared/partition.npz');order=np.argsort(partition['id']);ids=partition['id'][order]
    def check_partition(selection,part):
        at=np.searchsorted(ids,selection['id'])
        assert np.array_equal(ids[at],selection['id'])
        assert np.all(partition['partition'][order[at]]==part)
    check_partition(test,2);check_partition(val,1)
    (HERE/'bundle').mkdir();(HERE/'tests').mkdir();(HERE/'reused').mkdir()
    shutil.copy2(BASE/'cnn_bundle/validation.npz',HERE/'bundle/validation.npz')
    shutil.copy2(BASE/'cnn_bundle/public_checkpoint.pth',HERE/'bundle/public_checkpoint.pth')
    allx=[val['X']];allids=[val['id']];support=[];reused={}
    def counts(name,y,month):
        for code in range(7,12):
            for k,cls in enumerate(prior['classes']):
                support.append(dict(split=name,month=split['month_code_order'][code],service=cls,rows=int(((y==k)&(month==code)).sum())))
    counts('validation',val['y'],vm['month'])
    for seed in prior['seeds']:
        parent=load(BASE/'cnn_bundle'/f'train_s{seed}.npz')
        manifest=load(BASE/'prepared/label_budgets'/f'train_s{seed}.npz')
        assert np.array_equal(parent['id'],manifest['id'])
        keep=manifest['budget_rank']<1000
        train={k:v[keep] for k,v in parent.items()}
        assert np.bincount(train['y'],minlength=20).tolist()==[1000]*20
        for k,field in [('id','id_sha256'),('X','x_sha256'),('y','y_sha256')]:
            assert ah(train[k])==prior['subsets'][f'1000_s{seed}'][field]
        assert np.array_equal(train['X'],canonical(ppi[manifest['cache_row'][keep]].transpose(0,2,1)))
        check_partition(train,0);assert not np.intersect1d(train['id'],val['id']).size
        np.savez_compressed(HERE/'bundle'/f'train_s{seed}.npz',**train)
        counts(f'train_s{seed}',train['y'],manifest['month'][keep]);allx.append(train['X']);allids.append(train['id'])
        source=BASE/'cnn_label_curve/results'/f'n1000_s{seed}';target=HERE/'reused'/f'no_ipt_s{seed}'
        shutil.copytree(source,target)
        r=json.loads((target/'metrics.json').read_text())
        assert r['best_sha256']==digest(target/'best.pt')
        assert r['train_id_sha256']==ah(train['id']) and r['train_x_sha256']==ah(train['X'])
        assert r['validation_artifact_sha256']==digest(HERE/'bundle/validation.npz')
        assert r['initial_state_sha256']==prior['reference'][str(seed)]['initial_state_sha256']
        assert r['schedule']==prior['schedules'][f'1000_s{seed}']
        shutil.copy2(target/'metrics.json',target/'original_metrics.json')
        r.update(arm='no_ipt',reused=True,reused_from=str(source.relative_to(BASE)),
            train_artifact_sha256=digest(HERE/'bundle'/f'train_s{seed}.npz'),
            batch_order_sha256=r['schedule']['batch_order_sha256'],batch_sizes_sha256=r['schedule']['batch_sizes_sha256'])
        write_json(target/'metrics.json',r)
        reused[str(seed)]={f.name:digest(f) for f in target.iterdir() if f.is_file()}
    assert not np.intersect1d(test['id'],np.concatenate(allids)).size
    assert np.array_equal(meta[test['cache_row']]['id'],test['id'])
    assert np.array_equal(meta[test['cache_row']]['month'],test['month'])
    tx=canonical(ppi[test['cache_row']].transpose(0,2,1))
    reference=np.concatenate(allx)
    assert not contains(exact_keys(tx),exact_keys(reference)).any()
    unseen=~contains(sdkeys(tx),sdkeys(reference))
    np.savez_compressed(HERE/'tests/test_mixed.npz',X=tx,id=test['id'],y=test['y'],month=test['month'],common_size_dir_unseen=unseen)
    counts('test',test['y'],test['month'])
    with (HERE/'sample_counts.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(support[0]));w.writeheader();w.writerows(support)
    p=json.loads((BASE/'temporal_cnn/protocol.json').read_text())
    for key in ['january_curation','february_curation','january_curation_sha256','training','tests']:p.pop(key,None)
    p.update(months=dict(train=split['months'],validation=split['months'],test=['mixed']),
        month_code_order=split['month_code_order'],evaluation_months=split['months'],
        selection='Fixed pooled balanced validation Macro-F1, lower CE, earlier update; no test selection',
        primary_test='Original held-out pooled 302762 rows; all rows and original class frequencies; same predictions sliced by month',
        secondary_test='Common SIZE/DIR-unseen subset excluding both training seeds and validation',
        curation='Original exact3-input-group 70/15/15 split; partition-local curation; n1000 prior nested rows unchanged',
        source_hashes=split['source_hashes'],split_manifest_sha256=prior['split_manifest_sha256'],
        reused_artifacts=reused,new_fits=2,reused_fits=2,
        reused_environment=json.loads((BASE/'cnn_label_curve/results/environment.json').read_text()),
        prior_exposure='Historical same corpus used for development and previous temporal test. Current model fits and selection exclude pooled test rows; not a study-wide unseen dataset.',
        evaluation_policy='Score pooled test and each month once after selection; do not tune or select from these scores.',
        matched_temporal_comparison='Reuse saved January-trained April/May predictions on exactly the current April/May test IDs; descriptive only, no new model selection.')
    assert p['reused_environment']==p['environment']
    p['train_artifacts']={f.name:digest(f) for f in (HERE/'bundle').iterdir()}
    p['test_artifacts']={'test_mixed.npz':digest(HERE/'tests/test_mixed.npz')}
    p['data_checks']=dict(source_ids_disjoint=True,exact3_test_inputs_absent_from_train_validation=True,
        test_rows=len(tx),common_size_dir_unseen_rows=int(unseen.sum()),
        monthly_test_rows={m:int((test['month']==split['month_code_order'].index(m)).sum()) for m in split['months']})
    p['code_hashes']={name:digest(HERE/name) for name in ['run.py','evaluate.py','fixed_schedule.py','sources/cnn_comparison.py','colab_lr_multipliers.npy']}
    write_json(HERE/'protocol.json',p)
    transfer={'session':'capstone-cnn-mixed-20261115','status':'prepared',
        'scope':'Public CESNET first30 SIZE/DIR/IPT, labels and source row IDs; test month codes for reporting; public weights, two prior no-IPT task models and code. No packet payload, IP, domain or credentials.',
        'test_gate':'Upload test only after four selections downloaded and verified'}
    for kind,folders in [('train',['bundle','reused','sources']),('test',['tests'])]:
        path=HERE/f'{kind}_upload.zip'
        with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED) as z:
            for folder in folders:
                for f in sorted((HERE/folder).rglob('*')):
                    if f.is_file():z.write(f,f.relative_to(HERE))
            if kind=='train':
                for name in ['run.py','evaluate.py','fixed_schedule.py','protocol.json','colab_lr_multipliers.npy']:z.write(HERE/name,name)
        transfer[path.name]=dict(bytes=path.stat().st_size,sha256=digest(path))
    write_json(HERE/'transfer.json',transfer)
    print(json.dumps(dict(data_checks=p['data_checks'],transfer=transfer),indent=2))

if __name__=='__main__':main()
