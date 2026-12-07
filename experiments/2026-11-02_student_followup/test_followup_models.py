"""Focused contracts for model comparisons; no optimizer steps or model fitting."""

from pathlib import Path
import importlib.util
import json
import unittest

import torch
from torch.nn import functional as F

from followup_models import VARIANTS, make_model, transform_input


HERE = Path(__file__).resolve().parent
OLD = HERE.parent/'2026-11-01_student_improvements'/'student_variants.py'
spec = importlib.util.spec_from_file_location('old_students', OLD)
old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)


def sample(lengths=(30, 23, 15, 8, 1, 0)):
    x = torch.zeros(len(lengths), 3, 30)
    for n, length in enumerate(lengths):
        x[n, 0, :length] = torch.arange(length)*10
        x[n, 1, :length] = torch.where(torch.arange(length)%3 == 0, 1, -1)
        x[n, 2, :length] = torch.arange(length)*37+1
    return x


def same_state(a, b, ignore=()):
    aa = {k: v for k, v in a.state_dict().items() if not k.startswith(ignore)}
    bb = {k: v for k, v in b.state_dict().items() if not k.startswith(ignore)}
    return aa.keys() == bb.keys() and all(torch.equal(v, bb[k]) for k, v in aa.items())


class ModelContracts(unittest.TestCase):
    def test_old_baseline_and_embedding_exact(self):
        x = sample()
        for classes in [13, 20]:
            for seed in [201, 205]:
                for name, previous in [('baseline', 'baseline'), ('embedding', 'size_embedding'),
                                       ('prefix_fullstats', 'full_stats')]:
                    a = make_model(classes, name, seed).eval()
                    b = old.make_model(classes, previous, seed).eval()
                    self.assertTrue(same_state(a, b), (name, classes, seed))
                    stats = torch.zeros(len(x), 37)
                    with torch.inference_mode():
                        self.assertTrue(torch.equal(a(x, stats), b(x, stats)), name)

    def test_kd_and_control_initial_values(self):
        base = make_model(20, 'baseline', 201)
        for variant in ['no_size', 'size_dropout', 'batch64', 'batch256',
                        'batch64_updates', 'batch256_updates', 'mask_first8',
                        'prefix15', 'window20', 'sample_uniform15', 'sample_random15']:
            self.assertTrue(same_state(base, make_model(20, variant, 201)), variant)
        hybrid = make_model(20, 'hybrid', 201)
        for variant in [v for v in VARIANTS if v.startswith('hybrid')]:
            self.assertTrue(same_state(hybrid, make_model(20, variant, 201), ('projection.',)), variant)

    def test_jitter_bounds_mask_repeatability_and_eval(self):
        x = sample((30, 1, 0))
        x[0, 2, :2] = torch.tensor([1., 1500.])
        original = x.clone()
        a = transform_input(x, 'hybrid_jitter', True, torch.Generator().manual_seed(1))
        b = transform_input(x, 'hybrid_jitter', True, torch.Generator().manual_seed(1))
        self.assertTrue(torch.equal(a, b))
        self.assertTrue(torch.equal(x, original))
        self.assertTrue(torch.equal(a[:, :2], x[:, :2]))
        valid = x[:, 1] != 0
        self.assertLessEqual(float((a[:, 2]-x[:, 2]).abs().max()), 16)
        self.assertTrue(bool((a[:, 2][valid] >= 1).all()))
        self.assertTrue(bool((a[:, 2][valid] <= 1500).all()))
        self.assertTrue(bool((a[:, 2][~valid] == 0).all()))
        self.assertFalse(torch.equal(a[:, 2], x[:, 2]))
        self.assertTrue(torch.equal(transform_input(x, 'hybrid_jitter', False), x))

    def test_size_removal_and_flow_dropout_preserve_mask(self):
        x = sample((30,)*20)
        no_size = transform_input(x, 'no_size', False)
        self.assertTrue(torch.equal(no_size[:, :2], x[:, :2]))
        self.assertEqual(float(no_size[:, 2].abs().sum()), 0)
        dropped = transform_input(x, 'size_dropout', True, torch.Generator().manual_seed(37))
        kept = (dropped[:, 2] == x[:, 2]).all(-1)
        zero = (dropped[:, 2] == 0).all(-1)
        self.assertTrue(bool((kept|zero).all()))
        self.assertTrue(bool(kept.any() and zero.any()))
        self.assertTrue(torch.equal(dropped[:, :2], x[:, :2]))
        self.assertTrue(torch.equal(transform_input(x, 'size_dropout', False), x))

    def test_prefix_masking_preserves_positions_and_short_flows(self):
        x = sample()
        out = transform_input(x, 'mask_first8', False)
        self.assertEqual(float(out[:, :, :8].abs().sum()), 0)
        self.assertTrue(torch.equal(out[:, :, 8:], x[:, :, 8:]))
        self.assertEqual(float(out[3:].abs().sum()), 0)
        prefix = transform_input(x, 'prefix15', False)
        self.assertTrue(torch.equal(prefix[:, :, :15], x[:, :, :15]))
        self.assertEqual(float(prefix[:, :, 15:].abs().sum()), 0)

    def test_sampling_order_and_elapsed_intervals(self):
        x = sample()
        for variant in ['sample_uniform15', 'sample_random15', 'window20']:
            for training in [False, True]:
                out = transform_input(x, variant, training, torch.Generator().manual_seed(32))
                target = 20 if variant == 'window20' else 15
                for row, length in enumerate((30, 23, 15, 8, 1, 0)):
                    count = min(target, length)
                    self.assertEqual(int((out[row, 1] != 0).sum()), count)
                    self.assertEqual(float(out[row, :, count:].abs().sum()), 0)
                    if not count:
                        continue
                    indices = ((out[row, 2, :count]-1)/37).long()
                    self.assertTrue(bool((indices[1:] > indices[:-1]).all()))
                    self.assertTrue(torch.equal(out[row, 1, :count], x[row, 1, indices]))
                    elapsed = x[row, 0].cumsum(-1)[indices]
                    self.assertEqual(float(out[row, 0, 0]), 0)
                    self.assertTrue(torch.equal(out[row, 0, 1:count], elapsed.diff().clamp_max(65000)))
                    if variant == 'window20':
                        self.assertTrue(bool((indices.diff() == 1).all()))
                        if not training:
                            self.assertEqual(int(indices[0]), 0)
        self.assertTrue(torch.equal(transform_input(x, 'sample_random15', False),
                                    transform_input(x, 'sample_uniform15', False)))
        self.assertTrue(torch.equal(x, sample()))

    def test_interval_clipping_and_noncontiguous_validity(self):
        x = sample((30,))
        x[:, 0, 1:] = 65000
        out = transform_input(x, 'sample_uniform15', False)
        self.assertEqual(float(out[:, 0].max()), 65000)
        x = sample((12,))
        x[:, :, [1, 4, 6]] = 0
        out = transform_input(x, 'window20', False)
        self.assertEqual(int((out[0, 1] != 0).sum()), 9)
        self.assertTrue(torch.equal(out[0, 2, :9], x[0, 2][x[0, 1] != 0]))

    def test_all_variants_features_and_finite_gradients(self):
        x = sample()
        for variant in VARIANTS:
            m = make_model(20, variant, 201).eval()
            stats = torch.zeros(len(x), 37)
            logits, features = m(x, stats, return_features=True)
            self.assertEqual(tuple(logits.shape), (len(x), 20))
            self.assertEqual(tuple(features['attentions'].shape), (len(x), 2, 30))
            self.assertEqual(tuple(features['pooled'].shape), (len(x), m.output_channels))
            self.assertTrue(torch.isfinite(logits).all())
            a = features['attentions']
            norm = a.norm(dim=-1)
            self.assertTrue(torch.allclose(norm[norm > 0], torch.ones_like(norm[norm > 0]), atol=1e-6))
            self.assertTrue(bool((a * (~features['mask'])[:, None]).abs().sum() == 0))
            # Backpropagation contract only; no optimizer update or training run.
            loss = F.cross_entropy(logits, torch.arange(len(x)) % 20)
            if 'projected' in features:
                self.assertEqual(tuple(features['projected'].shape), (len(x), 448))
                loss = loss + (1-F.cosine_similarity(features['projected'],
                                                    torch.ones_like(features['projected']), dim=1)).mean()
            loss.backward()
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None), variant)
            if 'projected' in features:
                self.assertGreater(float(m.projection.weight.grad.abs().sum()), 0)
                m.projection.forward = lambda _: (_ for _ in ()).throw(AssertionError('Adapter used in inference'))
                self.assertTrue(torch.equal(m(x, stats), logits))


if __name__ == '__main__':
    torch.set_num_threads(1)
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(ModelContracts))
    print(json.dumps({'passed': result.wasSuccessful(), 'tests': result.testsRun,
                      'parameters_20': {v: sum(p.numel() for p in make_model(20, v, 201).parameters())
                                        for v in VARIANTS}}, indent=2))
    raise SystemExit(0 if result.wasSuccessful() else 1)
