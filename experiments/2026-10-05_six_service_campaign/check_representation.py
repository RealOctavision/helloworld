"""Focused checks of the new input-representation diagnostic, on existing data."""
import unittest
from pathlib import Path
import torch
from models import Teacher,parameter_digest
from representation_model import EmbeddedStudent
from train import load_split


class RepresentationChecks(unittest.TestCase):
    def test_public_lookup_matches_teacher(self):
        torch.manual_seed(42);model=EmbeddedStudent(True);reference=Teacher(True).embedding.backbone_model
        x=load_split(Path(__file__).parent/'data/seed42_n50_train.npz')['x'][:4]
        expected=torch.cat([reference.packet_ipt_nn_embedding(torch.bucketize(x[:,0].contiguous(),reference.ipt_bins)),
            (x[:,1]>0).to(x.dtype).unsqueeze(-1),(x[:,1]<0).to(x.dtype).unsqueeze(-1),
            reference.packet_size_nn_embedding(x[:,2].long())],dim=-1).transpose(1,2)
        torch.testing.assert_close(model.packet_embedding(x),expected)

    def test_shared_core_and_ce_kd_initialization(self):
        torch.manual_seed(43);random=EmbeddedStudent(False)
        torch.manual_seed(43);public=EmbeddedStudent(True)
        torch.manual_seed(43);public_kd=EmbeddedStudent(True)
        self.assertEqual(parameter_digest(public),parameter_digest(public_kd))
        for key,value in random.state_dict().items():
            if 'embedding.weight' not in key:torch.testing.assert_close(value,public.state_dict()[key])
        self.assertFalse(torch.equal(random.size_embedding.weight,public.size_embedding.weight))

    def test_finite_full_and_short_input_gradients(self):
        x=load_split(Path(__file__).parent/'data/seed42_n50_train.npz')['x'][:4]
        for packets in [5,30]:
            a=x.clone();a[:,:,packets:]=0;model=EmbeddedStudent(True)
            z=model(a);self.assertEqual(tuple(z.shape),(4,6));z.square().mean().backward()
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))

    def test_final_evaluator_can_restore_bound_representation_model(self):
        from campaign import build,evaluation_routes,HERE
        from models import digest
        cfg=dict(role='student',kind='embedded',feature_weight=0.,seed=42,embedding_init='public',
            representation_source_sha256=digest(HERE/'representation_model.py'))
        self.assertIsInstance(build(cfg),EmbeddedStudent)
        self.assertEqual(evaluation_routes(dict(representations={'seed42_n50':{'embedded_public_CE':'model'}})),{'model':'original_full30'})
        cfg['representation_source_sha256']='changed'
        with self.assertRaisesRegex(ValueError,'source changed'):build(cfg)


if __name__=='__main__':
    torch.set_num_threads(1);unittest.main()
