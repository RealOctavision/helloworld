"""Create matched soft-target adaptation inputs, excluding April labels and all May data."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,shutil,sys,zipfile
import numpy as np
H=Path(__file__).resolve().parent;C=H.parent;ROOT=C.parents[2]
sys.path.insert(0,str(ROOT/'experiments/2026-11-15_signature_groups'))
import adapt as A
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def dump(p,x):p.write_text(json.dumps(x,indent=2,ensure_ascii=False)+'\n')
def main():
    assert not (H/'protocol.json').exists(), 'Preserve frozen experiment'
    parent=json.loads((C/'protocol.json').read_text());sel=json.loads((C/'training/selection.json').read_text())
    assert sha(C/'protocol.json')==sel['protocol_sha256']
    post=C/'posthoc_em';ph=json.loads((post/'protocol.json').read_text())
    mm=json.loads((post/'metadata_manifest.json').read_text());iv=json.loads((post/'inference_verification.json').read_text())
    for f in ['train_s701.npz','train_s702.npz','validation.npz','public_checkpoint.pth']:
        assert sha(C/'bundle'/f)==parent['train_artifacts'][f]
    assert sha(C/'tests/test_202504.npz')==parent['test_artifacts']['test_202504.npz']
    assert sha(post/'metadata/202504.npz')==mm['202504']['sha256']
    assert sha(Path(A.__file__))==ph['input_hashes'][str(Path(A.__file__).relative_to(ROOT))]
    frozen=dict(created_utc=datetime.now(timezone.utc).isoformat(),question='Does April corrected soft-target training improve standalone May classification?',
        seeds=[701,702],input_arm='with_ipt',arms=['raw_soft','group_soft'],train_month='202501',validation_month='202502',
        adaptation_month='202504',test_month='202505',teacher='Each seed uses its own fixed original 1000/class CNN',
        targets='raw_soft: source-temperature-calibrated probabilities; group_soft: same probabilities after frozen daily group EM',
        target_temperature='Source February NLL grid, 60 candidates 0.3..5, same T applied to student KL; KL multiplied by T^2',
        loss='CE(student(source), true_source_y) + T^2 * KL(target_soft || softmax(student(April)/T))',
        source_target_batch=[64,64],april_passes=2,updates_per_pass=5925,total_updates=11850,
        learning_rate=1e-5,optimizer='AdamW',weight_decay=1e-4,warmup_updates=593,schedule='linear warmup then cosine to zero',
        sample_order='Same seed-specific April permutations and source replay indices in both arms; every April row twice; no confidence/class filtering',
        model='Existing pooled448 695593-parameter CNN, warm start from original selected checkpoint, frozen BN running statistics, affine trainable',
        precision='FP32, deterministic algorithms requested, TF32 disabled',
        selection='Use final fixed update 11850 only; February scores are diagnostic, no checkpoint selection or hyperparameter tuning',
        evaluation='No temperature, EM, groups, ensembles or target-time adaptation in May; plain single-CNN argmax',
        no_april_ground_truth=True,no_may_data_in_training_bundle=True,
        gpu_limit_seconds=3600,training_limit_seconds=3000,
        caveat='May was already evaluated earlier in this study. April is now adaptation data, never claimed as a held-out test. One fixed training recipe, two seeds.',
        parent_protocol_sha256=sha(C/'protocol.json'),adapt_code_sha256=sha(Path(A.__file__)),
        original_model_sha256={str(s):sel['models'][f'with_ipt_s{s}']['best_sha256'] for s in [701,702]},
        original_test_sha256=parent['test_artifacts']['test_202505.npz'],
        code_hashes={p.name:sha(p) for p in sorted(H.glob('*.py'))})
    dump(H/'protocol.json',frozen)
    B=H/'bundle';B.mkdir(exist_ok=False)
    for name in ['train_s701.npz','train_s702.npz','validation.npz','public_checkpoint.pth']:shutil.copyfile(C/'bundle'/name,B/name)
    april=np.load(C/'tests/test_202504.npz');meta=np.load(post/'metadata/202504.npz')
    X=april['X'];ids=april['id'];day=meta['day'];assert np.array_equal(meta['id'],ids)
    # Deliberately never access april['y'].
    np.savez_compressed(B/'april_inputs.npz',X=X,id=ids)
    g=A.groups(X,meta['qp']);records={}
    for seed in frozen['seeds']:
        name=f'with_ipt_s{seed}';checkpoint=C/f'training/{name}/best.pt';assert sha(checkpoint)==frozen['original_model_sha256'][str(seed)]
        shutil.copyfile(checkpoint,B/f'initial_s{seed}.pt')
        vp=np.load(C/f'training/{name}/validation_predictions.npz');val=np.load(B/'validation.npz')
        assert np.array_equal(vp['id'],val['id']) and np.array_equal(vp['y'],val['y'])
        T=float(A.fit_temperature(vp['logits'].astype(np.float64),val['y']))
        lp=post/f'logits/{name}_202504.npz';assert sha(lp)==iv['models'][name]['tests']['202504']['sha256']
        logits=np.load(lp);assert np.array_equal(logits['id'],ids);pr=A.softmax(logits['logits'].astype(np.float64)/T)
        q=np.empty_like(pr)
        for d in np.unique(day):
            m=day==d;gg=np.unique(g[m],return_inverse=True)[1];q[m]=A.em_group(pr[m],gg,10.0,30)
        old=np.load(post/f'predictions/{name}_202504.npz');assert np.array_equal(old['id'],ids)
        assert np.array_equal(pr.argmax(1),old['unadapted']) and np.array_equal(q.argmax(1),old['group_day'])
        for z in [pr,q]:assert np.isfinite(z).all() and (z>=0).all() and np.allclose(z.sum(1),1,rtol=0,atol=1e-12)
        raw32=pr.astype(np.float32);group32=q.astype(np.float32)
        np.savez_compressed(B/f'targets_s{seed}.npz',id=ids,raw_soft=raw32,group_soft=group32)
        records[str(seed)]=dict(temperature=T,rows=len(ids),argmax_changed_by_group=int((pr.argmax(1)!=q.argmax(1)).sum()),
            float32_raw_argmax_changes=int((raw32.argmax(1)!=pr.argmax(1)).sum()),float32_group_argmax_changes=int((group32.argmax(1)!=q.argmax(1)).sum()),
            raw_mean_confidence=float(pr.max(1).mean()),group_mean_confidence=float(q.max(1).mean()),
            raw_class_mass=pr.mean(0).tolist(),group_class_mass=q.mean(0).tolist())
        print('targets ready',seed,'T',T,flush=True)
    npz_keys={p.name:np.load(p).files for p in B.glob('*.npz')}
    assert 'y' not in npz_keys['april_inputs.npz'] and all('y' not in npz_keys[f'targets_s{s}.npz'] for s in frozen['seeds'])
    dump(H/'bundle_manifest.json',dict(files={p.name:sha(p) for p in B.iterdir()},targets=records,npz_keys=npz_keys))
    with zipfile.ZipFile(H/'train_upload.zip','w',zipfile.ZIP_DEFLATED) as z:
        for p in [H/'protocol.json',H/'bundle_manifest.json',H/'model.py',H/'run.py',*sorted(B.iterdir())]:z.write(p,p.relative_to(H))
    dump(H/'transfer.json',dict(train_archive_sha256=sha(H/'train_upload.zip'),train_archive_bytes=(H/'train_upload.zip').stat().st_size,
        scope='Public CESNET first30 PPI, row IDs, January labels, February validation, two existing task checkpoints and public initial weights, April soft predictions; no April labels or May data, payload, IP, domain or credentials',
        session='capstone-group-distill-20261115',state='prepared',compute_unit_balance_before=104.89))
    print('TRAIN_BUNDLE_READY',sha(H/'train_upload.zip'),flush=True)
if __name__=='__main__':main()
