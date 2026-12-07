"""Check label provenance and equal-step controls for extra teacher-labelled data."""
import unittest
import numpy as np
from semi_campaign import select_rows


class SemiChecks(unittest.TestCase):
    def setUp(self):
        self.ids=np.arange(100,196,dtype=np.uint32)
        self.pred=np.repeat(np.arange(6),16)
        self.known=dict(id=self.ids[np.arange(6)*16],y=np.arange(6))

    def test_additional_rows_are_teacher_labelled_and_exclude_known_ids(self):
        rows,y,known=select_rows(self.ids,self.known,self.pred,4,42,True)
        self.assertEqual(len(rows),24)
        np.testing.assert_array_equal(np.bincount(y,minlength=6),[4]*6)
        self.assertEqual(int(known.sum()),6)
        self.assertEqual(len(np.unique(rows)),24)
        self.assertFalse(np.isin(self.ids[rows[~known]],self.known['id']).any())
        np.testing.assert_array_equal(y[~known],self.pred[rows[~known]])
        altered=dict(self.known,y=self.known['y'][::-1].copy())
        r2,y2,k2=select_rows(self.ids,altered,self.pred,4,42,True)
        self.assertEqual(set(rows[~known]),set(r2[~k2]))
        # Only the supplied labelled rows can contribute manual ground truth.
        np.testing.assert_array_equal(y2[k2],altered['y'])

    def test_equal_size_supervised_control_repeats_only_known_samples(self):
        rows,y,known=select_rows(self.ids,self.known,self.pred,4,42,False)
        self.assertEqual(len(rows),24)
        self.assertTrue(known.all())
        self.assertEqual(len(np.unique(rows)),6)
        self.assertTrue(np.isin(self.ids[rows],self.known['id']).all())
        np.testing.assert_array_equal(np.bincount(y,minlength=6),[4]*6)
        a=select_rows(self.ids,self.known,self.pred,4,42,False)
        np.testing.assert_array_equal(rows,a[0])

    def test_missing_support_and_missing_known_id_fail_explicitly(self):
        with self.assertRaisesRegex(ValueError,'Insufficient teacher-predicted'):
            select_rows(self.ids,self.known,np.zeros(96,dtype=int),4,42,True)
        with self.assertRaisesRegex(ValueError,'Labelled ID absent'):
            select_rows(self.ids[:-16],self.known,self.pred[:-16],4,42,True)


if __name__=='__main__':unittest.main()
