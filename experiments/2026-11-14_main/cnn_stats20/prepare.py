"""Freeze a small code-only fusion package; reuse the approved training archive."""
import hashlib
import json
from pathlib import Path
import shutil
import zipfile

HERE=Path(__file__).resolve().parent;MAIN=HERE.parent
def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    cfg=json.loads((MAIN/'cnn_bundle/protocol.json').read_text())
    sources=HERE/'sources';sources.mkdir(exist_ok=False)
    assert digest(MAIN/'cnn_comparison.py')==cfg['runner_sha256']
    feature=MAIN.parent/'2026-11-02_student_followup/prefix_stats.py'
    reference=json.loads((MAIN/'statistics_20_37/protocol.json').read_text())
    assert digest(feature)==reference['code_hashes']['features']
    shutil.copyfile(MAIN/'cnn_comparison.py',sources/'cnn_comparison.py')
    shutil.copyfile(feature,sources/'prefix_stats.py')
    protocol={k:cfg[k] for k in ['classes','seeds','epochs','batch_size','lr','weight_decay','warmup_epochs']}
    protocol.update(variants=['baseline','fusion20'],
        architecture='Same no-IPT pretrained CNN; fusion adds Linear(20,20,bias=False) to class logits, algebraically a linear head over concatenated 448+20 features',
        initialization='Same public backbone and same 448-to-20 head initialization; additional 20-to-20 weights are zero',
        stats_columns=[0,1,3,4]+list(range(5,21)),
        features=reference['features']['no_ipt'],scaling='Training subset mean/std only, ddof=0, std<1e-8->1; float64 calculation then float32 input',
        parameters=dict(baseline=695593,fusion20=695993),
        optimizer='AdamW',scheduler='5-epoch warmup plus cosine',precision='FP32; TF32 disabled; deterministic algorithms',
        bn='Pretrained running statistics frozen; affine parameters trained',
        selection='Validation Macro-F1, lower CE, earlier epoch; fixed 50 epochs and 15650 updates each',
        baseline='Fresh paired baseline in the same runtime; prior Colab result kept as historical reference',
        test_scored=False,train_per_class=2000,validation_per_class=200,
        original_initial_hashes={str(s):json.loads((MAIN/f'cnn_development/no_ipt_s{s}/start.json').read_text())['initial_state_sha256'] for s in cfg['seeds']},
        original_model_protocol_sha256=digest(MAIN/'cnn_bundle/protocol.json'),
        split_manifest_sha256=cfg['split_manifest_sha256'],label_manifest_sha256=cfg['label_manifest_sha256'],
        data_artifacts=cfg['artifacts'],
        code_hashes={name:digest(HERE/name) for name in ['run.py','sources/cnn_comparison.py','sources/prefix_stats.py']})
    assert digest(MAIN/'prepared/manifest.json')==protocol['split_manifest_sha256']
    assert digest(MAIN/'prepared/label_budgets/manifest.json')==protocol['label_manifest_sha256']
    (HERE/'protocol.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2)+'\n')
    with zipfile.ZipFile(HERE/'code_upload.zip','w',zipfile.ZIP_DEFLATED) as z:
        for name in ['run.py','protocol.json','sources/cnn_comparison.py','sources/prefix_stats.py']:z.write(HERE/name,name)
    original=MAIN/'cnn_colab_upload.zip'
    assert digest(original)=='a0c7764784609221aae334ab578b62a51a929876db5e72662d8ad3a2cff90d3f'
    receipt=dict(data_archive=str(original),data_archive_sha256=digest(original),data_archive_bytes=original.stat().st_size,
        data_scope='Exactly the training archive explicitly approved earlier; same train/validation and public weights',
        code_archive_sha256=digest(HERE/'code_upload.zip'),code_archive_bytes=(HERE/'code_upload.zip').stat().st_size,
        code_scope='Code, feature definition, settings and hashes only; no new sample data or task-trained checkpoints')
    (HERE/'transfer.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n');print(json.dumps(receipt))


if __name__=='__main__':main()
