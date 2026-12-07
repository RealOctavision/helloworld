"""Focused checks for label isolation, prefix leakage, and scratch independence."""
import importlib.util
from pathlib import Path
import unittest
import tempfile
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent


class ProtocolTests(unittest.TestCase):
    def module(self, name):
        self.assertTrue((HERE / (name + '.py')).exists(), f'Missing {name} implementation')
        spec = importlib.util.spec_from_file_location(name, HERE / (name + '.py'))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def test_prefix_conflicts_retained_and_future_matches_removed(self):
        p = self.module('prepare_data')
        a = dict(X=np.ones((4, 3, 30), dtype=np.int32), y=np.array([1, 1, 2, 3]), id=np.arange(4))
        a['X'][3, 2, 2] = 22
        a['X'][1, 2, 20] = 99  # Same first five packets, longer input differs.
        out = p.unique_pairs(a)
        self.assertEqual(out['id'].tolist(), [0, 2, 3])
        filtered = p.exclude_seen(out, p.prefix_hashes(a['X'][:1]))
        self.assertEqual(filtered['id'].tolist(), [3])

    def test_ab_ignore_extra_truth_and_e_preserves_manual_labels(self):
        m = self.module('study_model')
        z = torch.tensor([[2., -1.], [-1., 2.]], requires_grad=True)
        target = torch.tensor([[-2., 2.], [2., -2.]])
        y = torch.tensor([0, 1]); changed = torch.tensor([0, 0])
        manual = torch.tensor([True, False])
        for arm in ['A', 'B']:
            self.assertTrue(torch.allclose(m.objective(z, y, target, manual, arm),
                                          m.objective(z, changed, target, manual, arm)))
        all_manual = torch.ones(2, dtype=torch.bool)
        self.assertTrue(torch.allclose(m.objective(z, y, target, all_manual, 'D'),
                                      m.objective(z, y, target, all_manual, 'E')))
        self.assertTrue(torch.allclose(m.objective(z, y, None, manual, 'C'), F.cross_entropy(z, y)))
        for arm in ['A', 'B', 'C', 'D', 'E']:
            loss = m.objective(z, y, target, manual, arm)
            self.assertTrue(torch.isfinite(torch.autograd.grad(loss, z, retain_graph=True)[0]).all())

    def test_scratch_has_no_checkpoint_dependency(self):
        m = self.module('study_model')
        with patch('torch.load', side_effect=AssertionError('Scratch loaded teacher weights')):
            model = m.CompactClassifier(20, pretrained=False)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 57032)
        x = torch.zeros(3, 3, 30); x[:, 1, :5] = 1; x[:, 2, :5] = 100
        self.assertEqual(tuple(model(x).shape), (3, 20))

    def test_matched_rows_and_hidden_extra_labels(self):
        r = self.module('run_campaign')
        cfg = r.config('diverse20', 5, 55, 'A', {})
        unique = dict(y=np.repeat(np.arange(20),200), manual=np.tile(np.arange(200)<40,20),
                      x=torch.zeros(4000,3,30),id=np.arange(4000),date=np.full(4000,'20250101'),source_sha256='fixed')
        selections=[]
        for arm in ['A','B','C','D','E','S']:
            cfg['arm']=arm
            tr,idx=r.training_rows(unique,cfg);selections.append(idx)
            self.assertEqual(len(idx),32000)
            self.assertEqual(len(np.unique(tr['source_id'])),4000)
            if arm in ['A','B']:
                self.assertTrue((tr['y'][~tr['manual']]==-1).all())
                self.assertTrue((tr['y'][tr['manual']]>=0).all())
        self.assertTrue(all(np.array_equal(selections[0],idx) for idx in selections))

    def test_incomplete_target_cache_recovers_but_corruption_fails(self):
        r=self.module('run_campaign')
        cfg=dict(cohort='fixture',packets=5,seed=55,role='teacher',classes=['one','two'])
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);teacher_path=root/'teacher';teacher_path.mkdir()
            teacher=r.build(cfg);torch.save(teacher.state_dict(),teacher_path/'best.pt')
            unique=dict(source_sha256='fixed',id=np.array([1,2]),x=torch.zeros(2,3,30))
            unique['x'][:,1,:5]=1;unique['x'][:,2,:5]=100
            target=root/'targets/fixture_p5_seed55.npz';target.parent.mkdir();target.write_bytes(b'interrupted write')
            with patch.object(r,'HERE',root):
                logits,sha=r.teacher_targets(cfg,teacher_path,unique,torch.device('cpu'))
                self.assertEqual(tuple(logits.shape),(2,2));self.assertTrue(torch.isfinite(logits).all())
                again,again_sha=r.teacher_targets(cfg,teacher_path,unique,torch.device('cpu'))
                self.assertTrue(torch.equal(logits,again));self.assertEqual(sha,again_sha)
                target.write_bytes(b'corrupted completed cache')
                with self.assertRaisesRegex(ValueError,'Target cache mismatch'):
                    r.teacher_targets(cfg,teacher_path,unique,torch.device('cpu'))


if __name__ == '__main__':
    unittest.main()
