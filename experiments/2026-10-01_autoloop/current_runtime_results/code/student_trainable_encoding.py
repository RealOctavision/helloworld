"""Same teacher-encoded student, with both lookup tables trainable."""
from contextlib import contextmanager
import hashlib
from pathlib import Path
import torch
from torch.nn import functional as F
import student_lab as s
import student_teacher_encoding as encoding
import student_width4


def source_sha256():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


@contextmanager
def enabled():
    with encoding.enabled():
        original_settings, original_factory = s.settings, s.make_model

        def frozen_config(config):
            result = dict(config)
            if result.get('input_encoding') == 'trainable_teacher':
                if result.get('trainable_encoding_sha256') != source_sha256():
                    raise ValueError('Unbound trainable encoding variant')
                result['input_encoding'] = 'frozen_teacher'
            return result

        def settings(config):
            result = original_settings(frozen_config(config))
            if config.get('input_encoding') == 'trainable_teacher':
                result['input_encoding'] = 'trainable_teacher'
            return result

        def make_model(config, pretrained=False):
            options = settings(config)
            model = original_factory(frozen_config(options), pretrained)
            if options.get('input_encoding') == 'trainable_teacher':
                model.size_embedding.requires_grad_(True)
                model.ipt_embedding.requires_grad_(True)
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
    candidate = dict(config, input_encoding='trainable_teacher', trainable_encoding_sha256=source_sha256())
    with enabled():
        frozen = s.make_model(config)
        model = s.make_model(candidate)
        model.load_state_dict(frozen.state_dict(), strict=True)
        x = torch.zeros(4, 3, 30)
        x[:3, 1, :12] = 1; x[1, 1, :6] = -1
        x[:3, 2, :12] = 500; x[:3, 0, 1:12] = 25
        assert torch.equal(model(x), frozen(x))
        assert s.parameter_digest(model) == s.parameter_digest(frozen)
        total = 349972 + 257 * len(s.legacy.CLASSES)
        assert sum(p.numel() for p in model.parameters()) == total
        assert sum(p.numel() for p in model.parameters() if p.requires_grad) == total
        assert sum(p.numel() for p in frozen.parameters() if p.requires_grad) == total - 32020
        before = {k: v.clone() for k, v in model.state_dict().items() if k.startswith(('size_embedding', 'ipt_'))}
        optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
        # The zero-initialized branch blocks embedding gradients on the first step.
        for step in range(2):
            optimizer.zero_grad(set_to_none=True)
            F.cross_entropy(model(x), torch.arange(4)).backward()
            assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
            if step:
                assert model.size_embedding.weight.grad.abs().sum() > 0
                assert model.ipt_embedding.weight.grad.abs().sum() > 0
            optimizer.step()
        for key in ['size_embedding.weight', 'ipt_embedding.weight']:
            assert not torch.equal(model.state_dict()[key], before[key])
        assert torch.equal(model.ipt_bins, before['ipt_bins'])
        restored = s.make_model(candidate)
        restored.load_state_dict(model.state_dict(), strict=True)
        assert torch.equal(restored(x), model(x))
        assert not frozen.size_embedding.weight.requires_grad and not frozen.ipt_embedding.weight.requires_grad
        for overrides in [{'trainable_encoding_sha256': 'bad'}, {'encoding_variant_sha256': 'bad'}]:
            try:
                s.make_model(dict(candidate, **overrides))
            except ValueError:
                pass
            else:
                raise AssertionError('Unbound source accepted')
    print('PASS: identical initialization/inference size; both lookup gradients and updates; fixed bins; strict reload; frozen compatibility; source binding')


if __name__ == '__main__':
    self_check()
