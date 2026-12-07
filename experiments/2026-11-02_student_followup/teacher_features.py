"""Frozen, matched M2 activations for feature distillation; inference only."""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PREVIOUS = ROOT / 'experiments/2026-11-01_student_improvements'
LEGACY = ROOT / 'experiments/2026-10-30_midterm_restart'
sys.path.insert(0, str(LEGACY))
from data import load_config
from models import Teacher


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def teacher_reference(cohort, seed):
    p = json.loads((PREVIOUS / 'protocol.json').read_text())
    return next(r for r in p['baseline_references'][cohort]
                if r['model'] == 'M2' and r['seed'] == seed)


def load_teacher(cohort, seed, public=False):
    cfg = load_config()
    classes = cfg['cohorts'][cohort]['classes']
    model = Teacher(len(classes), public, cfg)
    if public:
        path = ROOT / cfg['pretrained_checkpoint']
        meta = {'source': 'frozen_public_pretraining', 'checkpoint': str(path.relative_to(ROOT)),
                'sha256': digest(path), 'downstream_labels_used_to_fit_backbone': False}
    else:
        ref = teacher_reference(cohort, seed)
        path = ROOT / ref['checkpoint']
        assert digest(path) == ref['checkpoint_sha256']
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        model.load_state_dict(checkpoint['model'], strict=True)
        meta = {'source': 'matched_finetuned_M2', 'checkpoint': str(path.relative_to(ROOT)),
                'sha256': digest(path), 'downstream_labels_used_to_fit_backbone': True,
                'selected_epoch': ref['selected_step']}
    model.eval().requires_grad_(False)
    return model, meta


class TeacherCapture:
    """Hooks observe actual layers without changing the teacher forward path."""
    def __init__(self, model):
        self.values = {}
        self.handles = []
        layers = {'first': model.backbone.cnn_ppi[0],
                  'last': model.backbone.cnn_ppi[-1],
                  'pooled': model.backbone.cnn_ppi_global_pool}
        for key, layer in layers.items():
            self.handles.append(layer.register_forward_hook(
                lambda _m, _i, o, key=key: self.values.__setitem__(key, o)))

    def features(self, ppi):
        mask = ppi[:, 1] != 0
        att = torch.stack([self.values[k].float().square().mean(1) * mask
                           for k in ['first', 'last']], 1)
        return F.normalize(self.values['pooled'].float(), dim=1), F.normalize(att, dim=-1)

    def close(self):
        for h in self.handles:
            h.remove()


@torch.inference_mode()
def extract(model, X, device, batch=256):
    capture = TeacherCapture(model)
    model.to(device)
    pooled, attention, logits = [], [], []
    try:
        for start in range(0, len(X), batch):
            x = torch.as_tensor(X[start:start + batch], dtype=torch.float32, device=device)
            z = model(x)
            p, a = capture.features(x)
            pooled.append(p.cpu().numpy())
            attention.append(a.cpu().numpy())
            logits.append(z.cpu().numpy())
    finally:
        capture.close()
    return np.concatenate(pooled), np.concatenate(attention), np.concatenate(logits)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cohort', default='google_only20')
    parser.add_argument('--device', choices=['mps', 'cuda'], default='mps')
    args = parser.parse_args()
    assert torch.backends.mps.is_available() if args.device == 'mps' else torch.cuda.is_available()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    out = HERE / 'teacher_features'
    out.mkdir(exist_ok=True)
    records = []
    started = time.time()
    for seed in range(201, 206):
        source = PREVIOUS / 'inputs' / f'{args.cohort}_s{seed}.npz'
        target = out / f'{args.cohort}_s{seed}.npz'
        train = dict(np.load(source))
        if target.exists():
            cached = dict(np.load(target, allow_pickle=False))
            meta = json.loads(str(cached['meta_json']))
            assert meta['train_input_sha256'] == digest(source)
            assert np.array_equal(cached['id'], train['id'])
            assert str(cached['teacher_sha256']) == teacher_reference(args.cohort, seed)['checkpoint_sha256']
            records.append(dict(file=target.name, file_sha256=digest(target), bytes=target.stat().st_size, **meta))
            print(json.dumps({'seed': seed, 'reused_verified_cache': True}), flush=True)
            continue
        model, meta = load_teacher(args.cohort, seed)
        # A small independent CPU vs GPU comparison protects hook and device parity.
        p_cpu, a_cpu, z_cpu = extract(model, train['X'][:32], 'cpu')
        pooled, attention, logits = extract(model, train['X'], args.device)
        errors = {'cpu_gpu_logits': float(np.max(np.abs(z_cpu - logits[:32]))),
                  'cpu_gpu_pooled': float(np.max(np.abs(p_cpu - pooled[:32]))),
                  'cpu_gpu_attentions': float(np.max(np.abs(a_cpu - attention[:32]))),
                  'matched_cached_logits': float(np.max(np.abs(train['teacher_logits'] - logits)))}
        assert max(errors.values()) < .002, errors
        assert pooled.shape == (len(train['id']), 448)
        assert attention.shape == (len(train['id']), 2, 30)
        assert np.isfinite(pooled).all() and np.isfinite(attention).all()
        valid = train['X'][:, 1] != 0
        assert np.all(attention * (~valid[:, None]) == 0)
        assert np.allclose(np.linalg.norm(pooled, axis=1), 1, atol=1e-5)
        norms = np.linalg.norm(attention, axis=-1)
        assert np.all((norms == 0) | np.isclose(norms, 1, atol=1e-5))
        meta.update(cohort=args.cohort, seed=seed, n=len(train['id']),
                    train_input_sha256=digest(source), device=args.device,
                    pooled_hook='backbone.cnn_ppi_global_pool; before feature refinement; 448D; L2 norm',
                    attention_hooks=['backbone.cnn_ppi.0 [N,192,30]', 'backbone.cnn_ppi.3 [N,448,30]'],
                    attention_transform='channel mean squared activation, original DIR!=0 mask, time L2 norm',
                    errors=errors, model_training=False)
        np.savez_compressed(target, id=train['id'], pooled=pooled, attentions=attention,
                            logits=logits, teacher_sha256=np.array(meta['sha256']),
                            meta_json=np.array(json.dumps(meta, ensure_ascii=False)))
        records.append(dict(file=target.name, file_sha256=digest(target), bytes=target.stat().st_size, **meta))
        dump(out / 'index.json', dict(completed=len(records) == 5, records=records,
                                    elapsed_seconds=time.time() - started, inference_only=True))
        print(json.dumps({'seed': seed, 'n': len(train['id']), 'errors': errors,
                          'bytes': target.stat().st_size}), flush=True)
        del model
        if args.device == 'mps':
            torch.mps.empty_cache()


if __name__ == '__main__':
    main()
