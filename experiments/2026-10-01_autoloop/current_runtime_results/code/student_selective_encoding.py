"""Learn just SIZE or IPT in the existing teacher-encoded student."""
from contextlib import contextmanager
import hashlib
from pathlib import Path
import torch
from torch.nn import functional as F
import student_lab as s
import student_teacher_encoding as encoding
import student_trainable_encoding as trainable
import student_width4


def source_sha256():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


@contextmanager
def enabled():
    with trainable.enabled():
        original_settings, original_factory = s.settings, s.make_model

        def alias(config):
            result = dict(config)
            if result.get('input_encoding') == 'selective_teacher':
                if (result.get('selective_encoding_sha256') != source_sha256()
                        or result.get('lookup_trainable') not in ['size', 'ipt']):
                    raise ValueError('Unsupported or unbound selective lookup')
                result['input_encoding'] = 'trainable_teacher'
            return result

        def settings(config):
            result = original_settings(alias(config))
            if config.get('input_encoding') == 'selective_teacher':
                result['input_encoding'] = 'selective_teacher'
            return result

        def make_model(config, pretrained=False):
            options = settings(config)
            model = original_factory(alias(options), pretrained)
            if options.get('input_encoding') == 'selective_teacher':
                model.size_embedding.requires_grad_(options['lookup_trainable'] == 'size')
                model.ipt_embedding.requires_grad_(options['lookup_trainable'] == 'ipt')
                model.options = options
            return model

        s.settings, s.make_model = settings, make_model
        try:
            yield
        finally:
            s.settings, s.make_model = original_settings, original_factory


def self_check():
    torch.set_num_threads(1)
    config = dict(model='M5', architecture='width4', seed=42, feature_weight=0.,
        capacity_variant_sha256=student_width4.source_sha256(),
        input_encoding='frozen_teacher', encoding_variant_sha256=encoding.source_sha256())
    with enabled():
        frozen = s.make_model(config)
        x = torch.zeros(4, 3, 30)
        x[:3, 1, :12] = 1; x[1, 1, :6] = -1
        x[:3, 2, :12] = 500; x[:3, 0, 1:12] = 25
        total = sum(p.numel() for p in frozen.parameters())
        for component, added in [('size', 30020), ('ipt', 2000)]:
            candidate = dict(config, input_encoding='selective_teacher', lookup_trainable=component,
                selective_encoding_sha256=source_sha256(), trainable_encoding_sha256=trainable.source_sha256())
            model = s.make_model(candidate); model.load_state_dict(frozen.state_dict(), strict=True)
            assert torch.equal(model(x), frozen(x))
            assert s.parameter_digest(model) == s.parameter_digest(frozen)
            assert sum(p.numel() for p in model.parameters()) == total
            assert sum(p.numel() for p in model.parameters() if p.requires_grad) == total - 32020 + added
            optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
            for step in range(2):
                optimizer.zero_grad(set_to_none=True)
                F.cross_entropy(model(x), torch.arange(4)).backward()
                for name in ['size', 'ipt']:
                    gradient = getattr(model, name+'_embedding').weight.grad
                    if name != component: assert gradient is None
                    elif step: assert torch.isfinite(gradient).all() and gradient.abs().sum() > 0
                optimizer.step()
            for name in ['size', 'ipt']:
                assert torch.equal(getattr(model, name+'_embedding').weight,
                    getattr(frozen, name+'_embedding').weight) == (name != component)
            assert torch.equal(model.ipt_bins, frozen.ipt_bins)
            restored = s.make_model(candidate); restored.load_state_dict(model.state_dict(), strict=True)
            assert torch.equal(restored(x), model(x))
            for overrides in [dict(selective_encoding_sha256='bad'), dict(trainable_encoding_sha256='bad'),
                              dict(encoding_variant_sha256='bad'), dict(lookup_trainable='both')]:
                try: s.make_model(dict(candidate, **overrides))
                except ValueError: pass
                else: raise AssertionError('Invalid component or unbound source accepted')
    print('PASS: exact initial outputs/state; selected-only gradients and updates; frozen table and bins unchanged; strict reload and source binding')


if __name__ == '__main__':
    self_check()
