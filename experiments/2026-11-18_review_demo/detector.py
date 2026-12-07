"""Frozen 20-class model and feature-distance review score; no maliciousness labels."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXP = ROOT / 'experiments/2026-11-06_mixed20_paired_final'
PREP = ROOT / 'experiments/2026-10-30_midterm_restart/prepared/google_included20'
STRESS = EXP / 'review/open_set_stress'
SOURCE = ROOT / 'side_experiments/2026-11-06_specificity53/unused_may'
sys.path.insert(0, str(EXP / 'factorized_control'))
from factor_model import load_compact


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


class Detector:
    def __init__(self, policy=None):
        torch.set_num_threads(2)
        torch.backends.nnpack.set_flags(False)
        lock = json.loads((STRESS / 'calibration_lock.json').read_text())
        self.record = lock['models']['I_KD_50_s201']
        self.classes = lock['classes']
        path = ROOT / self.record['path']
        if sha(path) != self.record['sha256']:
            raise ValueError('Model hash mismatch')
        self.model = load_compact(path)
        self.policy = policy
        self.bank = None
        if policy is not None:
            if policy['model_sha256'] != self.record['sha256'] or policy['classes'] != self.classes:
                raise ValueError('Policy/model mismatch')
            if sha(HERE / 'reference.npz') != policy['reference_sha256']:
                raise ValueError('Reference hash mismatch')
            with np.load(HERE / 'reference.npz') as z:
                self.bank = torch.from_numpy(z['features'])

    @torch.inference_mode()
    def features(self, x):
        logits, features = [], []
        captured = []
        hook = self.model.head.register_forward_pre_hook(lambda module, args: captured.append(args[0]))
        try:
            for start in range(0, len(x), 96):
                batch = torch.from_numpy(np.asarray(x[start:start+96], dtype='float32'))
                out = self.model(batch)
                h = torch.nn.functional.normalize(captured.pop(), dim=1)
                if not torch.isfinite(out).all() or not torch.isfinite(h).all():
                    raise ValueError('Non-finite model output')
                logits.append(out.numpy())
                features.append(h.numpy())
        finally:
            hook.remove()
        return np.concatenate(logits), np.concatenate(features)

    @torch.inference_mode()
    def scores(self, logits, features):
        msp = torch.from_numpy(logits).softmax(1).amax(1).numpy()
        distances = []
        for start in range(0, len(features), 128):
            similarity = torch.from_numpy(features[start:start+128]) @ self.bank.T
            kth = similarity.topk(5, dim=1).values[:, -1]
            distances.append((2 - 2*kth).clamp_min(0).numpy())
        return {'msp': msp, 'knn': np.concatenate(distances)}

    def predict(self, x):
        logits, features = self.features(x)
        scores = self.scores(logits, features)
        result = []
        for i in range(len(x)):
            order = np.argsort(logits[i])[::-1][:3]
            distance = float(scores['knn'][i])
            result.append(dict(service=self.classes[int(order[0])], candidates=[self.classes[int(j)] for j in order],
                distance=distance, threshold=self.policy['thresholds']['knn'], msp=float(scores['msp'][i]),
                review=distance > self.policy['thresholds']['knn']))
        return result
