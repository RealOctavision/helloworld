"""Opt-in numerical variant; enter factory() for training AND model reloads.

Old helper files remain unchanged. The config fingerprints this file, and full
downstream checkpoints carry a buffer so an unpatched loader rejects them.
This fixes a reproduced mechanism, not proof of the unsaved terminal failure.
"""
from contextlib import contextmanager
import hashlib
import math
from pathlib import Path
from types import MethodType
import torch
from cesnet_models.architectures.multimodal_cesnet_enhanced import AdaptiveGeM
import teacher_lab

MODE = 'global_logmeanexp_fp64_v1'


def configuration(config):
    return dict(config, gem_mode=MODE,
                gem_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())


def forward(pool, x):
    assert pool.output_size == 1 and x.shape[-1] > 0
    p = torch.as_tensor(pool.p, dtype=torch.float64, device=x.device)
    assert bool(torch.isfinite(p).all()) and bool((p != 0).all()), 'Invalid GeM exponent'
    log_values = x.double().clamp(min=pool.eps).log()
    return ((torch.logsumexp(p * log_values, dim=-1, keepdim=True)
             - math.log(x.shape[-1])) / p).exp().to(x.dtype)


@contextmanager
def factory():
    original = teacher_lab.make_model

    def make_model(config, pretrained=False):
        model = original(config, pretrained=pretrained)
        if config.get('gem_mode') is None:
            return model
        assert config['gem_mode'] == MODE
        assert config['gem_source_sha256'] == configuration({})['gem_source_sha256']
        pools = [module for module in model.modules() if isinstance(module, AdaptiveGeM)]
        assert len(pools) == 1 and pools[0].output_size == 1
        pools[0].forward = MethodType(forward, pools[0])
        model.register_buffer('_stable_gem_version', torch.tensor(1, dtype=torch.uint8))
        return model

    teacher_lab.make_model = make_model
    try:
        yield
    finally:
        teacher_lab.make_model = original


def self_check(device='cpu'):
    original_nonfinite = []
    for exponent in [3., 6.7403178215026855, 7.5, 8., 20.]:
        for values in [torch.zeros(2, 3, 5), torch.logspace(-7, 2, 30).reshape(2, 3, 5)]:
            x = values.detach().clone().to(device).requires_grad_()
            pool = AdaptiveGeM(1, p=exponent, learnable_p=True).to(device)
            y = forward(pool, x)
            y.sum().backward()
            assert torch.isfinite(y).all() and torch.isfinite(x.grad).all() and torch.isfinite(pool.p.grad).all()
            ref_x = values.detach().clone().to(device=device, dtype=torch.float64).requires_grad_()
            reference = AdaptiveGeM(1, p=exponent, learnable_p=True).to(device=device, dtype=torch.float64)
            ref_y = reference(ref_x)
            ref_y.sum().backward()
            torch.testing.assert_close(y.double(), ref_y, rtol=2e-6, atol=1e-10)
            torch.testing.assert_close(x.grad.double(), ref_x.grad, rtol=2e-5, atol=1e-7)
            torch.testing.assert_close(pool.p.grad.double(), reference.p.grad, rtol=2e-5, atol=1e-7)
        old = AdaptiveGeM(1, p=exponent, learnable_p=True).to(device)
        old(torch.zeros(2, 3, 5, device=device)).sum().backward()
        if not torch.isfinite(old.p.grad).all():
            original_nonfinite.append(exponent)
    config = dict(model='M1', name='numerical_check', tap='pooled', seed=42)
    before = teacher_lab.make_model(config)
    original_factory = teacher_lab.make_model
    with factory():
        stable = teacher_lab.make_model(configuration(config))
        for key, value in before.state_dict().items():
            assert torch.equal(value, stable.state_dict()[key]), key
        try:
            before.load_state_dict(stable.state_dict(), strict=True)
        except RuntimeError:
            pass
        else:
            raise AssertionError('Unpatched loader accepted a numerical-variant checkpoint')
    assert teacher_lab.make_model is original_factory
    print(dict(check='stable GeM forward/input-gradient/p-gradient versus FP64 reference; unchanged initialization; loader marker',
               device=device, original_nonfinite_exponents=original_nonfinite, stable_all_finite=True))


if __name__ == '__main__':
    import sys
    self_check('cuda' if '--cuda' in sys.argv else 'cpu')
