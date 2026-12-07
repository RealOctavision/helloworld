import unittest
import numpy as np
from paired_uncertainty import paired_bootstrap,f1


class PairedChecks(unittest.TestCase):
    def test_identical_models_have_zero_paired_uncertainty(self):
        y=np.repeat(np.arange(6),4);p=y.copy();p[1]=2
        r=paired_bootstrap(y,p[None,:],p[None,:],repetitions=20)
        self.assertEqual(r['mean_difference_pp'],0.)
        self.assertEqual(r['conditional_95pct_interval_pp'],[0.,0.])

    def test_swapped_pairs_reverse_the_interval(self):
        y=np.repeat(np.arange(6),4);p=y.copy();p[:2]=1
        a=paired_bootstrap(y,p[None,:],y[None,:],repetitions=20)
        b=paired_bootstrap(y,y[None,:],p[None,:],repetitions=20)
        self.assertAlmostEqual(a['mean_difference_pp'],100*(1-f1(y,p)))
        np.testing.assert_allclose(a['conditional_95pct_interval_pp'],-np.asarray(b['conditional_95pct_interval_pp'])[::-1])


if __name__=='__main__':unittest.main()
