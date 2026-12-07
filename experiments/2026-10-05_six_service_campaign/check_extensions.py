"""Interruption checks for queued phases, using isolated synthetic artifacts."""
import json
from pathlib import Path
import tempfile
import unittest
import io
from contextlib import redirect_stdout
from unittest.mock import patch
import representation_campaign as rep
import optimization_campaign as opt
from train import write_json


class ExtensionChecks(unittest.TestCase):
    def interrupted_comparison(self,module,klass,expected):
        with tempfile.TemporaryDirectory() as d,patch.object(module,'HERE',Path(d)):
            p=Path(d);(p/'representation_model.py').write_text('# fixture\n')
            worker=object.__new__(klass);worker.original={'seed42_n50':{'teacher_pretrained':'teacher'}}
            worker.main={'seed42_n50':{'retained_previous_arm':'retained'}};calls=[]
            def fit(cfg,teacher=None):
                calls.append(cfg)
                if len(calls)==3:raise TimeoutError('simulated cutoff before third arm')
                out=p/cfg['name'];out.mkdir()
                result=dict(config=cfg,binding={'initial_parameter_sha256':'same'},epochs_run=cfg['epochs'])
                write_json(out/'metrics.json',result);return out,result
            worker.fit=fit
            with self.assertRaises(TimeoutError):worker.comparison(42,50)
            file='representation_results.json' if module is rep else 'optimization_results.json'
            saved=json.loads((p/file).read_text())['seed42_n50']
            self.assertEqual(set(saved),{'retained_previous_arm',*expected})
            self.assertEqual(set(worker.main['seed42_n50']),set(saved))

    def test_representation_keeps_completed_pair_on_cutoff(self):
        self.interrupted_comparison(rep,rep.RepresentationCampaign,['embedded_random_CE','embedded_random_KD'])

    def test_optimization_keeps_completed_pair_on_cutoff(self):
        self.interrupted_comparison(opt,opt.OptimizationCampaign,['small_e100_CE','small_e100_KD'])

    def test_complete_temporal_evaluation_does_not_hide_incomplete_phase(self):
        import report
        with tempfile.TemporaryDirectory() as d,patch.object(report,'HERE',Path(d)):
            p=Path(d);(p/'data').mkdir();(p/'results').mkdir()
            write_json(p/'comparison_readout.json',dict(updated_utc='fixture',complete_fit_count=2,total_fit_seconds=1,
                aggregates=[],registered_rows=[]))
            write_json(p/'status.json',{'status':'complete'})
            write_json(p/'temporal_evaluation.json',dict(status='complete',evaluated=2,requested=2))
            write_json(p/'data/manifest.json',{})
            write_json(p/'representation_summary.json',dict(status='incomplete',replicate=True,rows=[{},{}]))
            with redirect_stdout(io.StringIO()):report.main()
            text=(p/'REPORT.md').read_text()
            self.assertIn('패킷 임베딩: 2/36 학습, 미완료/진행 중',text)
            self.assertIn('최적화 횟수: 미시작/진행 중',text)
            self.assertIn('동결 후 평가 완료: 2/2 모델',text)

    def test_privileged_targets_match_ids_labels_and_only_add_future_packets(self):
        import privileged_campaign as privileged
        from train import load_split
        from campaign import evaluation_routes
        short=load_split(privileged.HERE/'prefix_data/packet5_seed42_n50_train.npz')
        full=load_split(privileged.HERE/'prefix_data/packet30_seed42_n50_train.npz')
        privileged.verify_alignment(short,full,5)
        changed=dict(full);changed['id']=full['id'][::-1].copy()
        with self.assertRaisesRegex(ValueError,'alignment differs'):privileged.verify_alignment(short,changed,5)
        self.assertEqual(evaluation_routes(dict(privileged={'packet5_seed42_n50':{'small_privilegedKD':'model'}})),{'model':'prefix5'})

    def test_prefix_representation_routes_to_its_own_input_count(self):
        from campaign import evaluation_routes
        selection=dict(prefix_representations={f'packet{n}_seed42_n50':{'embedded_public_KD':f'model{n}'} for n in [5,10,30]})
        self.assertEqual(evaluation_routes(selection),{f'model{n}':f'prefix{n}' for n in [5,10,30]})


if __name__=='__main__':unittest.main()
