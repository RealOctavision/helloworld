"""Reuse the approved archive; freeze selection, schedule, and old results."""
import json
from pathlib import Path
import shutil
import zipfile
import numpy as np

HERE=Path(__file__).resolve().parent;MAIN=HERE.parent


def main():
    sources=HERE/'sources';sources.mkdir(exist_ok=True)
    shutil.copyfile(MAIN/'cnn_comparison.py',sources/'cnn_comparison.py')
    from run import digest,array_hash,select,schedule_audit,verify_lr
    verify_lr('cpu')
    colab_lr_hash=array_hash(np.load(HERE/'colab_lr_multipliers.npy'))
    cfg=json.loads((MAIN/'cnn_bundle/protocol.json').read_text())
    assert digest(sources/'cnn_comparison.py')==cfg['runner_sha256']
    labels=json.loads((MAIN/'prepared/label_budgets/manifest.json').read_text())
    split=json.loads((MAIN/'prepared/manifest.json').read_text())
    assert digest(MAIN/'prepared/manifest.json')==cfg['split_manifest_sha256']
    assert digest(MAIN/'prepared/label_budgets/manifest.json')==cfg['label_manifest_sha256']
    subsets={};schedules={};reference={}
    with np.load(MAIN/'cnn_bundle/validation.npz') as z:val=dict(z)
    def keys(x):return np.ascontiguousarray(x[:,1:,:],dtype='<i4').reshape(len(x),60).view('V240').reshape(-1)
    for seed in [701,702]:
        path=MAIN/f'prepared/label_budgets/train_s{seed}.npz'
        assert digest(path)==labels['artifacts'][path.name]['sha256']
        with np.load(path) as z:rows=dict(z)
        with np.load(MAIN/f'cnn_bundle/train_s{seed}.npz') as z:train=dict(z)
        assert np.array_equal(rows['id'],train['id']) and np.array_equal(rows['y'],train['y'])
        assert np.array_equal(rows['budget_rank'],np.tile(np.arange(2000),20))
        oldpath=MAIN/f'prepared/train_s{seed}.npz';assert digest(oldpath)==split['artifacts'][oldpath.name]
        with np.load(oldpath) as z:oldids=z['id']
        previous_ids=np.empty(0,dtype=oldids.dtype)
        for budget in [200,1000,2000]:
            selected=select(train,budget);assert np.isin(previous_ids,selected['id']).all();previous_ids=selected['id']
            assert np.array_equal(selected['id'],rows['id'][rows['budget_rank']<budget])
            if budget==200:assert np.array_equal(np.sort(selected['id']),np.sort(oldids))
            subsets[f'{budget}_s{seed}']=dict(rows=len(selected['id']),id_sha256=array_hash(selected['id']),
                x_sha256=array_hash(selected['X']),y_sha256=array_hash(selected['y']),
                no_ipt_identical_validation_rows_present_in_train=int(np.isin(keys(val['X']),np.unique(keys(selected['X']))).sum()))
            schedules[f'{budget}_s{seed}']=schedule_audit(budget,seed)
            schedules[f'{budget}_s{seed}']['lr_multipliers_sha256']=colab_lr_hash
        folder=MAIN/f'cnn_development/no_ipt_s{seed}'
        metrics=json.loads((folder/'metrics.json').read_text())
        assert metrics['completed_updates']==15650 and metrics['parameters']==695593
        assert schedules[f'2000_s{seed}']['batch_order_sha256']==metrics['batch_order_sha256']
        reference[str(seed)]=dict(path=f'../cnn_development/no_ipt_s{seed}',
            initial_state_sha256=metrics['initial_state_sha256'],batch_order_sha256=metrics['batch_order_sha256'],
            artifact_hashes={name:digest(folder/name) for name in ['metrics.json','start.json','history.json','best.pt','validation_predictions.npz']})
    environment=json.loads((MAIN/'cnn_development/environment.json').read_text())
    protocol={k:cfg[k] for k in ['classes','seeds','batch_size','lr','weight_decay','bn','precision','pooling']}
    protocol.update(model=cfg['model'],arm='no_ipt',budgets=[200,1000,2000],new_budgets=[200,1000],
        selection='same 50 validation checks every 313 updates; maximum Macro-F1, lower CE, earlier update',
        sampling='Per-class ordinal rank < budget, verified against the existing budget_rank manifest; no new sample selection',
        schedule='50 blocks of 40000 examples: concatenate full shuffled data passes, split into 312 batches of 128 + 1 batch of 64 per block',
        updates=15650,examples_seen=2000000,warmup_updates=1565,validation_interval_updates=313,
        optimizer='AdamW',test_scored=False,reference=reference,subsets=subsets,schedules=schedules,
        reference_environment={k:environment[k] for k in ['python','torch','cuda','numpy','cesnet_models','device']},
        data_artifacts=cfg['artifacts'],split_manifest_sha256=cfg['split_manifest_sha256'],label_manifest_sha256=cfg['label_manifest_sha256'],
        original_model_protocol_sha256=digest(MAIN/'cnn_bundle/protocol.json'),
        lr_reference='Original schedule formula executed in the reference Colab environment; exact CUDA comparison, CPU-only preflight allows 2e-16 multiplier roundoff',
        code_hashes={name:digest(HERE/name) for name in ['run.py','sources/cnn_comparison.py','colab_lr_multipliers.npy']})
    (HERE/'protocol.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2)+'\n')
    with zipfile.ZipFile(HERE/'code_upload.zip','w',zipfile.ZIP_DEFLATED) as z:
        for name in ['run.py','sources/cnn_comparison.py','protocol.json','colab_lr_multipliers.npy']:z.write(HERE/name,name)
    archive=MAIN/'cnn_colab_upload.zip';assert digest(archive)=='a0c7764784609221aae334ab578b62a51a929876db5e72662d8ad3a2cff90d3f'
    receipt=dict(data_archive_bytes=archive.stat().st_size,data_archive_sha256=digest(archive),
        code_archive_bytes=(HERE/'code_upload.zip').stat().st_size,code_archive_sha256=digest(HERE/'code_upload.zip'),
        scope='Same previously approved public training/validation archive, plus code/settings/hashes only; subsets recovered from existing row order; no task-trained checkpoints or test data uploaded')
    (HERE/'transfer.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n');print(json.dumps(receipt))


if __name__=='__main__':main()
