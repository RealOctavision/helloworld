"""Export only the fixed training and validation subsets for remote CNN fitting."""
import json
import shutil
import sys
import zipfile
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0,str(HERE.parent/'2026-10-30_midterm_restart'))
from data import canonical, digest, save_npz, write_json


def main():
    prepared = HERE/'prepared'
    split = json.loads((prepared/'manifest.json').read_text())
    labels = prepared/'label_budgets'
    budget = json.loads((labels/'manifest.json').read_text())
    assert digest(prepared/'manifest.json')==budget['source_split_manifest_sha256']
    bundle = HERE/'cnn_bundle'
    bundle.mkdir(exist_ok=False)
    ppi = np.load(ROOT/split['cache']/'ppi.npy',mmap_mode='r')
    sources = {}
    source_records = {}
    for name in ['validation','train_s701','train_s702']:
        path = prepared/f'{name}.npz' if name=='validation' else labels/f'{name}.npz'
        expected = split['artifacts'][path.name] if name=='validation' else budget['artifacts'][path.name]['sha256']
        assert digest(path)==expected
        with np.load(path) as z: rows = dict(z)
        x = canonical(ppi[rows['cache_row']].transpose(0,2,1))
        save_npz(bundle/f'{name}.npz',X=x,id=rows['id'],y=rows['y'])
        source_records[name] = dict(source_artifact_sha256=expected,rows=len(x),
            per_class=np.bincount(rows['y'],minlength=20).tolist())
        sources[name] = (x,rows['id'])
    # The split is defined by all three PPI channels. Removing a channel can
    # collapse distinct observations; report this instead of silently resplitting.
    def keys(x):
        return np.ascontiguousarray(x[:,1:,:],dtype='<i4').reshape(len(x),60).view('V240').reshape(-1)
    valkeys = keys(sources['validation'][0])
    overlap = {}
    for seed in [701,702]:
        x, ids = sources[f'train_s{seed}']
        assert not np.intersect1d(ids,sources['validation'][1]).size
        overlap[str(seed)] = int(np.isin(valkeys,np.unique(keys(x))).sum())
    cfg = json.loads((HERE.parent/'2026-10-30_midterm_restart/config.json').read_text())
    checkpoint = ROOT/cfg['pretrained_checkpoint']
    assert digest(checkpoint)==cfg['pretrained_sha256']
    shutil.copyfile(checkpoint,bundle/'public_checkpoint.pth')
    protocol = dict(model='CESNET pretrained 30pktTCNET backbone + newly initialized 20-service head',
        classes=split['classes'],seeds=[701,702],arms=['no_ipt','with_ipt'],
        train_per_class=2000,validation_per_class=200,epochs=50,batch_size=128,
        optimizer='AdamW',lr=.0001,weight_decay=.0001,warmup_epochs=5,scheduler='cosine',
        updates_per_fit=15650,precision='FP32; TF32 disabled; deterministic algorithms',
        bn='pretrained running mean/variance frozen; affine parameters trainable',
        pooling='same stable log-space GeM in both arms',
        selection='max validation Macro-F1, lower CE, earlier epoch',
        intervention='zero raw IPT channel from first training step through every evaluation',
        public_pretraining='same three-channel QUIC22 checkpoint in both arms; downstream ablation only',
        primary_evaluation='fixed balanced validation; model selection scores',test_scored=False,
        no_ipt_identical_validation_rows_present_in_train=overlap,
        split_caveat='Full SIZE/DIR/IPT exact groups are separate. SIZE/DIR-only collisions reported; session/device independence not established.',
        source_records=source_records,label_manifest_sha256=digest(labels/'manifest.json'),
        split_manifest_sha256=digest(prepared/'manifest.json'),
        runner_sha256=digest(HERE/'cnn_comparison.py'),
        artifacts={p.name:digest(p) for p in sorted(bundle.iterdir()) if p.is_file()})
    write_json(bundle/'protocol.json',protocol)
    with zipfile.ZipFile(HERE/'cnn_colab_upload.zip','w',zipfile.ZIP_DEFLATED) as z:
        z.write(HERE/'cnn_comparison.py','cnn_comparison.py')
        for p in sorted(bundle.iterdir()): z.write(p,f'cnn_bundle/{p.name}')
    print(json.dumps(dict(upload_bytes=(HERE/'cnn_colab_upload.zip').stat().st_size,
        train_rows=40000,validation_rows=4000,no_ipt_validation_overlap=overlap,
        upload_sha256=digest(HERE/'cnn_colab_upload.zip'),test_uploaded=False)))


if __name__=='__main__': main()
