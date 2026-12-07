import hashlib
from pathlib import Path
import numpy as np
import torch

def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def parameter_digest(model):
    h = hashlib.sha256()
    for k, v in sorted(model.state_dict().items()):
        h.update(k.encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def make_scheduler(optimizer, epochs, steps, warmup_epochs=2):
    warmup = round(warmup_epochs * steps)
    if not 0 < warmup < epochs * steps:
        raise ValueError('Invalid warmup length')
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs * steps - warmup)
    linear = torch.optim.lr_scheduler.LinearLR(optimizer, total_iters=warmup)
    return torch.optim.lr_scheduler.SequentialLR(optimizer, [linear, cosine], [warmup])

def prepare_inputs(raw):
    return torch.from_numpy(np.ascontiguousarray(raw, dtype=np.float32))

def make_optimizer(model, lr, weight_decay, mode='standard'):
    groups=[dict(params=[p for p in model.parameters() if p.requires_grad and p.ndim>1],weight_decay=weight_decay),dict(params=[p for p in model.parameters() if p.requires_grad and p.ndim<=1],weight_decay=0.)]
    return torch.optim.AdamW(groups,lr=lr)
