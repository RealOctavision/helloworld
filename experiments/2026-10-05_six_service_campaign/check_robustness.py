"""Check new seed sampling, short visibility and separate aggregation."""
import unittest
import numpy as np
from robustness_campaign import sampled_short_split
from campaign import evaluation_routes
from readout import aggregate


class RobustnessChecks(unittest.TestCase):
    def test_fixed_seed_balanced_short_split(self):
        source=dict(X=np.ones((120,3,30),dtype=np.int32),y=np.repeat(np.arange(6),20),
            id=np.arange(120),date=np.full(120,'20250101'),hash=np.arange(120).astype('S64'))
        a=sampled_short_split(source,45,10);b=sampled_short_split(source,45,10)
        np.testing.assert_array_equal(a['id'],b['id'])
        np.testing.assert_array_equal(np.bincount(a['y'],minlength=6),[10]*6)
        self.assertEqual(len(np.unique(a['id'])),60);self.assertFalse(a['X'][:,:,5:].any())
        self.assertFalse(np.array_equal(a['id'],sampled_short_split(source,46,10)['id']))

    def test_matching_short_evaluation_route(self):
        self.assertEqual(evaluation_routes({'robustness':{'packet5_seed45_n50':{'robust_teacher_pretrained':'t','robust_embedded_pseudo_KD':'s'}}}),{'t':'prefix5','s':'prefix5'})

    def test_ten_seed_summary_has_its_own_expected_count(self):
        rows=[dict(arm='robust_embedded_pseudo_KD',seed=s,development_macro_f1=90.) for s in range(45,55)]
        r=aggregate(rows,'development_macro_f1',['arm'])[0]
        self.assertTrue(r['all_expected_seeds_present']);self.assertEqual(r['expected_seed_count'],10)


if __name__=='__main__':unittest.main()
