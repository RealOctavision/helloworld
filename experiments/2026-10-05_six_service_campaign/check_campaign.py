"""Focused preflight checks for the overnight campaign; no full training."""
import unittest
import numpy as np
import torch
from torch.nn import functional as F

from models import Student, Teacher, loss_kd, make_optimizer, make_scheduler
from train import load_split,train_stage
from pathlib import Path
import tempfile
from unittest.mock import patch,Mock
from cesnet_models.architectures.multimodal_cesnet_enhanced import AdaptiveGeM
from models import stable


class CampaignChecks(unittest.TestCase):
    def test_kd_reference_and_detached_teacher(self):
        a = torch.tensor([[2., -1., .2], [-.4, .5, 2.]], requires_grad=True)
        t = torch.tensor([[.3, 1., -.2], [1., -1., .5]], requires_grad=True)
        y = torch.tensor([0, 2])
        ref = .7 * F.cross_entropy(a, y) + .3 * 4 * F.kl_div(
            F.log_softmax(a / 2, 1), F.softmax(t.detach() / 2, 1), reduction='batchmean')
        got = loss_kd(a, y, t, .3, 2)
        torch.testing.assert_close(got, ref)
        got.backward()
        self.assertIsNone(t.grad)
        self.assertTrue(torch.isfinite(a.grad).all())

    def test_student_initialization_and_shapes(self):
        x = torch.zeros(3, 3, 30)
        x[:, 1, :4] = torch.tensor([1., -1., 1., -1.])
        x[:, 2, :4] = 1200
        for kind in ['small', 'width4', 'residual']:
            torch.manual_seed(42); a = Student(kind)
            torch.manual_seed(42); b = Student(kind)
            self.assertTrue(all(torch.equal(v, b.state_dict()[k]) for k,v in a.state_dict().items()))
            scores, features = a(x, return_features=True)
            self.assertEqual(scores.shape, (3,6))
            self.assertEqual(features.shape[0],3)
            self.assertTrue(torch.isfinite(scores).all())

    def test_full_pretrained_neck_and_frozen_pool(self):
        t = Teacher(pretrained=True)
        self.assertEqual(t.embedding.fc.out_features,256)
        self.assertEqual(t.head.in_features,256)
        self.assertFalse(t.embedding.backbone_model.cnn_ppi_global_pool[0].p.requires_grad)
        x = torch.zeros(2,3,30); x[:,1,:2] = torch.tensor([1.,-1.]); x[:,2,:2] = 1200
        t.eval(); z=t(x)
        self.assertEqual(z.shape,(2,6)); self.assertTrue(torch.isfinite(z).all())
        o=make_optimizer(t,1e-4,1e-3,'standard')
        seen=[id(p) for g in o.param_groups for p in g['params']]
        self.assertEqual(len(seen),len(set(seen)))
        self.assertEqual(set(seen),{id(p) for p in t.parameters() if p.requires_grad})
        no_decay={id(p) for g in o.param_groups if g['weight_decay']==0 for p in g['params']}
        self.assertNotIn(id(t.embedding.bn.weight),seen) # Frozen affine is intentionally excluded.
        self.assertIn(id(t.embedding.backbone_model.packet_size_nn_embedding.weight),no_decay)
        unfrozen=Teacher(pretrained=False,freeze_bn=False)
        o2=make_optimizer(unfrozen,1e-4,1e-3,'layerwise')
        no_decay2={id(p) for g in o2.param_groups if g['weight_decay']==0 for p in g['params']}
        self.assertIn(id(unfrozen.embedding.bn.weight),no_decay2)

    def test_batchwise_warmup_then_decay(self):
        m=Student('small'); o=make_optimizer(m,1e-3,1e-3,'standard')
        s=make_scheduler(o,epochs=10,steps=5,warmup_epochs=2)
        lrs=[]
        for _ in range(50):
            lrs.append(o.param_groups[0]['lr']); o.step(); s.step()
        self.assertAlmostEqual(lrs[0],1e-3/3)
        self.assertAlmostEqual(lrs[10],1e-3)
        self.assertLess(lrs[-1],lrs[10]/100)

    def test_real_splits_nested_and_disjoint(self):
        base=Path(__file__).parent/'data'
        for seed in [42,43,44]:
            small=load_split(base/f'seed{seed}_n50_train.npz')
            big=load_split(base/f'seed{seed}_n1000_train.npz')
            val=load_split(base/f'seed{seed}_n1000_validation.npz')
            self.assertEqual(np.bincount(small['y']).tolist(),[40]*6)
            self.assertTrue(set(small['id'])<=set(big['id']))
            self.assertFalse(set(big['id']) & set(val['id']))
            self.assertFalse(set(big['hash']) & set(val['hash']))

    def test_expired_deadline_never_reports_complete(self):
        base=Path(__file__).parent/'data'
        tr=load_split(base/'seed42_n50_train.npz');v=load_split(base/'seed42_n50_validation.npz')
        with tempfile.TemporaryDirectory() as d:
            cfg=dict(name='expired',role='student',kind='small',seed=42,epochs=4,batch=64,lr=.001,
                     weight_decay=.001,mode='standard',warmup_epochs=1,alpha=0.,tau=2.,feature_weight=0.,patience=0)
            result=train_stage(Path(d),Student('small'),tr,v,cfg,torch.device('cpu'),deadline=0)
            self.assertEqual(result['status'],'deadline')
            self.assertFalse((Path(d)/'metrics.json').exists())

    def test_stable_pool_value_and_input_gradient(self):
        torch.manual_seed(7)
        x=(torch.rand(2,8,30)+.1).requires_grad_();y=x.detach().clone().requires_grad_()
        a=AdaptiveGeM(1,p=3.,learnable_p=True);b=stable.StableGeM(1,p=3.,learnable_p=True)
        z=a(x);w=b(y);torch.testing.assert_close(z,w,atol=1e-6,rtol=1e-5)
        z.sum().backward();w.sum().backward();torch.testing.assert_close(x.grad,y.grad,atol=1e-6,rtol=1e-5)

    def test_epoch_resume_matches_uninterrupted_cpu(self):
        base=Path(__file__).parent/'data';tr=load_split(base/'seed42_n50_train.npz');v=load_split(base/'seed42_n50_validation.npz')
        cfg=dict(name='resume',role='student',kind='small',seed=42,epochs=4,batch=64,lr=.001,
                 weight_decay=.001,mode='standard',warmup_epochs=1,alpha=0.,tau=2.,feature_weight=0.,patience=0)
        with tempfile.TemporaryDirectory() as d:
            a=Path(d)/'full';b=Path(d)/'resumed'
            constant=dict(accuracy=.5,macro_f1=.5,cross_entropy=1.,per_class=[],confusion_matrix=[])
            with patch('train.metrics',return_value=constant):
                torch.manual_seed(42);full=train_stage(a,Student('small'),tr,v,cfg,torch.device('cpu'),1e20)
                torch.manual_seed(42)
                with patch('train.time.time',side_effect=[0]*16+[2]):
                    partial=train_stage(b,Student('small'),tr,v,cfg,torch.device('cpu'),1)
                self.assertEqual(partial['status'],'deadline')
                # A best export from an uncommitted epoch must never override the
                # selection state carried by the atomic epoch checkpoint.
                saved=torch.load(b/'best.pt',weights_only=True)
                torch.save({k:torch.zeros_like(value) for k,value in saved.items()},b/'best.pt')
                torch.manual_seed(42);done=train_stage(b,Student('small'),tr,v,cfg,torch.device('cpu'),1e20)
                self.assertEqual(full['validation'],done['validation'])
                sa=torch.load(a/'best.pt',weights_only=True);sb=torch.load(b/'best.pt',weights_only=True)
                self.assertTrue(all(torch.equal(sa[k],sb[k]) for k in sa))

    def test_expired_evaluation_does_not_read_future(self):
        import campaign
        with tempfile.TemporaryDirectory() as d,patch('campaign.HERE',Path(d)),patch('campaign.DEADLINE',0):
            c=campaign.Campaign()
            self.assertFalse(c.evaluate())
            self.assertFalse((Path(d)/'frozen_selection.json').exists())

    def test_frozen_selection_is_authoritative_and_blocks_tuning(self):
        import campaign,json,shutil
        with tempfile.TemporaryDirectory() as d,patch('campaign.HERE',Path(d)):
            p=Path(d);(p/'data').mkdir()
            (p/'frozen_selection.json').write_text(json.dumps(dict(main={},followups={})))
            (p/'data/test_manifest.json').write_text('{}')
            shutil.copyfile(Path(__file__).parent/'data/seed42_n50_validation.npz',p/'data/test_march.npz')
            c=campaign.Campaign();c.main={'changed_after_freeze':{'unregistered':'missing_model'}}
            self.assertTrue(c.evaluate())
            with self.assertRaisesRegex(RuntimeError,'frozen'):
                campaign.main(finalize=False)

    def test_incomplete_finalizer_never_marks_complete(self):
        import campaign
        fake=Mock();fake.evaluate.return_value=False
        child=Mock();child.poll.return_value=None
        with tempfile.TemporaryDirectory() as d,patch('campaign.HERE',Path(d)),\
             patch('campaign.Campaign',return_value=fake),patch('campaign.torch.backends.mps.is_available',return_value=True),\
             patch('campaign.subprocess.Popen',return_value=child),patch('campaign.update') as update:
            campaign.main(finalize=True)
            self.assertEqual(update.call_args.kwargs['status'],'evaluation_deadline')

    def test_frozen_prefix_models_receive_matching_packet_views(self):
        import campaign,json,shutil
        from models import digest
        from train import write_json
        source=Path(__file__).parent/'prefix_data'
        with tempfile.TemporaryDirectory() as d,patch('campaign.HERE',Path(d)):
            p=Path(d);out=p/'prefix_data';out.mkdir();prefixes={};artifacts={}
            for n in [5,30]:
                model_path=p/f'model{n}';model_path.mkdir()
                cfg=dict(role='student',kind='small',feature_weight=0.,seed=42,packet_count=n)
                torch.save(Student('small').state_dict(),model_path/'best.pt')
                write_json(model_path/'metrics.json',dict(config=cfg,artifacts={'best.pt':digest(model_path/'best.pt')}))
                prefixes[f'packet{n}_seed42_n50']={'small_CE':str(model_path)}
                name=f'packet{n}_test_march.npz'
                shutil.copyfile(source/f'packet{n}_seed42_n50_validation.npz',out/name)
                artifacts[name]={'sha256':digest(out/name)}
            write_json(p/'frozen_selection.json',dict(main={},followups={},prefixes=prefixes))
            write_json(out/'test_manifest.json',dict(artifacts=artifacts,frozen_sha256=digest(p/'frozen_selection.json')))
            seen=[]
            def prediction(model,x,device,deadline):
                seen.append(x.clone());return torch.zeros(len(x),6)
            c=campaign.Campaign();c.device=torch.device('cpu')
            with patch('campaign.predict',side_effect=prediction),patch('campaign.torch.mps.empty_cache'):
                self.assertTrue(c.evaluate())
            self.assertEqual(len(seen),2)
            self.assertTrue(any(x[:,:,5:].count_nonzero()==0 for x in seen))
            self.assertTrue(any(x[:,:,5:].count_nonzero()>0 for x in seen))
            result=json.loads((p/'model5/test_march.json').read_text())
            self.assertEqual(result['dataset'],'prefix5')
            self.assertEqual(result['test_sha256'],artifacts['packet5_test_march.npz']['sha256'])

    def test_development_candidates_require_three_seeds_and_respect_cost_rule(self):
        import campaign
        from train import write_json
        with tempfile.TemporaryDirectory() as d:
            selection=dict(main={})
            for seed in [42,43,44]:
                arms={}
                for arm,score,parameters in [('small_CE',.95,19462),('residual_CE',.96,76038),
                    ('width4_CE',.962,299014),('embedded_public_CE',.955,56122),('incomplete',.999,1)]:
                    if arm=='incomplete' and seed==44:continue
                    p=Path(d)/f'{seed}_{arm}';p.mkdir()
                    write_json(p/'metrics.json',dict(config=dict(role='student',seed=seed,budget=50),
                        validation=dict(macro_f1=score),inference_parameters=parameters))
                    arms[arm]=str(p)
                selection['main'][f'seed{seed}_n50']=arms
            chosen=campaign.development_recommendations(selection)
            self.assertEqual(len(chosen),1)
            self.assertEqual(chosen[0]['arm'],'embedded_public_CE')
            self.assertEqual([r['seed'] for r in chosen[0]['runs']],[42,43,44])

    def test_source_integrity_is_checked_before_temporal_preparation(self):
        import campaign
        from models import digest
        from train import write_json
        with tempfile.TemporaryDirectory() as d,patch('campaign.HERE',Path(d)):
            p=Path(d);(p/'data').mkdir();source=p/'source';source.write_bytes(b'fixed-source')
            (p/'prepare.py').write_text('# immutable preparation\n')
            write_json(p/'data/manifest.json',dict(source=str(source),source_sha256=digest(source),script_sha256=digest(p/'prepare.py')))
            self.assertEqual(campaign.preparation_binding({})['source_sha256'],digest(source))
            source.write_bytes(b'changed-source')
            with self.assertRaisesRegex(ValueError,'dataset checksum changed'):campaign.preparation_binding({})


if __name__=='__main__':
    torch.set_num_threads(1)
    unittest.main()
