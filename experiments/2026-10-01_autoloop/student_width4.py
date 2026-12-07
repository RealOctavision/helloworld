"""Opt-in wider continuous-input student; original experiment helpers stay immutable."""
from contextlib import contextmanager
from pathlib import Path
import hashlib
import torch
from torch import nn
import student_lab


def source_sha256():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


@contextmanager
def enabled():
    original_settings, original_factory = student_lab.settings, student_lab.make_model

    def settings(config):
        if config.get('architecture') != 'width4':
            return original_settings(config)
        if config.get('capacity_variant_sha256') != source_sha256():
            raise ValueError('width4 implementation hash missing or changed')
        result = original_settings(dict(config, architecture='width2'))
        result['architecture'] = 'width4'
        return result

    def make_model(config, pretrained=False):
        if config.get('architecture') != 'width4':
            return original_factory(config, pretrained=pretrained)
        options = settings(config)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(options['seed'])
            model = student_lab.Student(dict(options, architecture='width2'))
            model.options = options
            model.blocks = nn.ModuleList([nn.Conv1d(3, 128, 5, padding=2),
                nn.Conv1d(128, 256, 3, padding=1), nn.Conv1d(256, 256, 3, padding=1)])
            model.head = nn.Linear(256, len(student_lab.legacy.CLASSES))
            model.adapter = nn.Linear(256, 448, bias=False) if options['feature_weight'] else nn.Identity()
        return model

    student_lab.settings, student_lab.make_model = settings, make_model
    try:
        yield
    finally:
        student_lab.settings, student_lab.make_model = original_settings, original_factory


def self_check():
    torch.set_num_threads(2)
    original_factory = student_lab.make_model
    baseline = student_lab.make_model(dict(architecture='width2'))
    cfg = dict(architecture='width4', capacity_variant_sha256=source_sha256(), seed=42)
    x = torch.zeros(2, 3, 30)
    x[:, 1, :8] = 1
    x[:, 0, :8] = 10
    x[:, 2, :8] = 1200
    with enabled():
        unchanged = student_lab.make_model(dict(architecture='width2'))
        assert student_lab.parameter_digest(baseline) == student_lab.parameter_digest(unchanged)
        assert torch.equal(baseline(x), unchanged(x))
        ce = student_lab.make_model(dict(cfg, model='M3'))
        kd = student_lab.make_model(dict(cfg, model='M5'))
        assert student_lab.parameter_digest(ce) == student_lab.parameter_digest(kd)
        assert [layer.out_channels for layer in ce.blocks] == [128, 256, 256]
        assert sum(p.numel() for p in ce.parameters()) == 297472 + 257 * len(student_lab.legacy.CLASSES)
        scores = ce(x)
        assert scores.shape == (2, len(student_lab.legacy.CLASSES)) and torch.isfinite(scores).all()
        scores.sum().backward()
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in ce.parameters())
        restored = student_lab.make_model(dict(cfg, seed=43))
        restored.load_state_dict(ce.state_dict(), strict=True)
        assert torch.equal(scores, restored(x))
        for bad in [{k:v for k,v in cfg.items() if k != 'capacity_variant_sha256'}, dict(cfg, capacity_variant_sha256='changed')]:
            try:
                student_lab.make_model(bad)
            except ValueError:
                pass
            else:
                raise AssertionError('Unbound width4 implementation accepted')
    assert student_lab.make_model is original_factory
    try:
        original_factory(cfg)
    except ValueError:
        pass
    else:
        raise AssertionError('width4 silently loaded without its explicit implementation')
    print('PASS: original width2 unchanged; width4 paired initialization, shapes, finite gradients, strict reload and source binding')


if __name__ == '__main__':
    self_check()
