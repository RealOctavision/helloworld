"""Ensure short-input pseudo labels never expose later packets or hidden ground truth."""
import unittest
import numpy as np
from prefix_semi_campaign import visible_pool,extra_eligible,mixture_rows


class PrefixSemiChecks(unittest.TestCase):
    def test_hidden_packets_do_not_affect_the_visible_input_or_hash(self):
        x=np.ones((3,3,30),dtype=np.int32);x[:,2]=500
        source=dict(X=x,id=np.arange(3),date=np.full(3,'20250101'),y=np.array([5,4,3]))
        view=visible_pool(source,5)
        changed=dict(source,X=x.copy(),y=np.array([0,0,0]));changed['X'][:,:,5:]=10000
        other=visible_pool(changed,5)
        np.testing.assert_array_equal(view['X'],other['X']);np.testing.assert_array_equal(view['hash'],other['hash'])
        self.assertFalse(view['X'][:,:,5:].any());self.assertNotIn('y',view)

    def test_keep_conflicting_manual_inputs_but_no_extra_visible_duplicates(self):
        ids=np.arange(10,16);hashes=np.array(['same','same','same','extra','extra','last'])
        keep=extra_eligible(ids,hashes,np.array([10,11]))
        np.testing.assert_array_equal(np.flatnonzero(keep),[0,1,3,5])

    def test_unique_extras_repeat_without_repeating_manual_labels(self):
        ids=np.arange(60);hashes=np.array([str(i) for i in ids]);pred=np.repeat(np.arange(6),10)
        known=dict(id=ids[np.arange(6)*10],y=np.arange(6))
        rows,y,origin=mixture_rows(ids,hashes,known,pred,4,8,42,True)
        self.assertEqual(len(rows),48);self.assertEqual(int(origin.sum()),6)
        self.assertFalse(np.isin(ids[rows[~origin]],known['id']).any())
        np.testing.assert_array_equal(np.bincount(y,minlength=6),[8]*6)
        for c in range(6):self.assertEqual(len(np.unique(rows[y==c])),4)
        np.testing.assert_array_equal(y[~origin],pred[rows[~origin]])

    def test_frozen_short_data_models_use_the_matching_temporal_view(self):
        from campaign import evaluation_routes
        self.assertEqual(evaluation_routes(dict(prefix_semis={'packet5_seed42_n50':{'embedded_pseudo_KD':'m5'},
            'packet10_seed42_n50':{'embedded_pseudo_KD':'m10'}})),{'m5':'prefix5','m10':'prefix10'})


if __name__=='__main__':unittest.main()
