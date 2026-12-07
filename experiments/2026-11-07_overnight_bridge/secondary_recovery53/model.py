"""The original archived 53-way standalone model or its explicitly factorized version."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'all53'))
import paired as p
from student_predictor import PatternReadout, DEF, tokens

ARMS = ('original','direct','rank_kd','full_kd','rank_ce')
NAME = 'student447'
SPEC = p.core.read(p.LEGACY / 'students/selected.json')['models'][NAME]
assert SPEC['mode'] == 'pattern' and SPEC['strength'] == .85


def tensors_sha(state):
    h = hashlib.sha256()
    for name, tensor in state.items():
        h.update(name.encode())
        a = tensor.detach().cpu().contiguous().numpy()
        h.update(str(a.dtype).encode())
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def count(net):
    return sum(x.numel() for x in net.parameters())


def factorize(backbone):
    target = backbone.encoder.cnn_ppi[2].downsample
    old = target[1]
    assert old.bias is None and old.weight.shape == (384,256,1) and old.stride == (1,) and old.padding == (0,)
    a, b = nn.Conv1d(256,72,1,bias=False), nn.Conv1d(72,384,1,bias=False)
    with torch.no_grad():
        w = old.weight[:,:,0].double()
        u,s,v = torch.linalg.svd(w,full_matrices=False)
        root = s[:72].sqrt()
        a.weight[:,:,0].copy_(root[:,None]*v[:72])
        b.weight[:,:,0].copy_(u[:,:72]*root[None,:])
        recon = b.weight[:,:,0].double() @ a.weight[:,:,0].double()
        err = float((w-recon).norm()/w.norm())
        assert abs(err-float(s[72:].norm()/s.norm())) < 1e-8
        assert float((recon-u[:,:72]@(s[:72,None]*v[:72])).abs().max()) < 1e-6
    target[1] = nn.Sequential(a,b)
    return dict(relative_weight_error=err, retained_frobenius_energy=1-err*err,
                original_weight_sha=p.digest_array(w.numpy()),reconstructed_weight_sha=p.digest_array(recon.numpy()))


class Standalone(nn.Module):
    def __init__(self, seed, low_rank):
        super().__init__()
        row = SPEC['runs'][str(seed)]
        assert p.core.sha(row['base_path']) == row['base_sha256']
        assert p.core.sha(row['head_path']) == row['head_sha256']
        self.backbone = p.original.load_model(row['base_path']).eval()
        self.factorization = factorize(self.backbone) if low_rank else {}
        self.views = p.original.ph.MiddleViews(self.backbone, True)
        cp = torch.load(row['head_path'],map_location='cpu',weights_only=True)
        self.head = PatternReadout(NAME,len(cp['mean'])).eval()
        self.head.load_state_dict(cp['model'])
        self.register_buffer('mean',cp['mean'])
        self.register_buffer('std',cp['std'])
        assert count(self) == (542910 if low_rank else 595134)

    def forward(self,x):
        # The deployed forward disables autograd. Use its identical underlying equations
        # during fitting so the already-installed middle-feature hooks also carry gradients.
        base, features = self.views.forward.__wrapped__(self.views,x)
        raw = ((features-self.mean)/self.std).clamp(-8,8)
        return base + SPEC['strength'] * self.head(raw,tokens(x,DEF[NAME][0]))

    def fit_mode(self):
        self.train()
        self.backbone.encoder.eval()
        assert not any(layer.training for layer in self.modules() if isinstance(layer,nn.modules.batchnorm._BatchNorm))


def load_variant(seed,arm):
    assert seed in (501,502) and arm in ARMS
    net = Standalone(seed,arm in ('direct','rank_ce','rank_kd'))
    if arm in ('rank_ce','rank_kd','full_kd'):
        cp = HERE / f'{arm}_{seed}.pt'
        digest = json.loads((HERE / f'seed_{seed}.json').read_text())['arms'][arm]['checkpoint_sha']
        assert digest == p.core.sha(cp)
        net.load_state_dict(torch.load(cp,map_location='cpu',weights_only=True))
    return net.eval()


@torch.inference_mode()
def predict(net,x):
    net.eval()
    batches = []
    for i in range(0,len(x),256):
        data = torch.as_tensor(np.ascontiguousarray(x[i:i+256],dtype='f4'))
        batches.append(net(data).softmax(1).argmax(1).cpu().numpy().astype('u1'))
    return np.concatenate(batches)
