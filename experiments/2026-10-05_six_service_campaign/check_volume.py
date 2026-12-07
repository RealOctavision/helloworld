"""Unique-input counts must change without changing manual-label weight or steps."""
import unittest
import numpy as np
from volume_campaign import subset_rows


class VolumeChecks(unittest.TestCase):
    def setUp(self):
        self.base=dict(y=np.repeat(np.arange(6),12),label_origin=np.tile([1,1]+[0]*10,6).astype(np.uint8))

    def test_nested_extras_keep_occurrences_and_manual_positions_fixed(self):
        small=subset_rows(self.base,4,42);large=subset_rows(self.base,8,42)
        for rows,size in [(small,4),(large,8)]:
            self.assertEqual(len(rows),72)
            np.testing.assert_array_equal(self.base['y'][rows],self.base['y'])
            np.testing.assert_array_equal(self.base['label_origin'][rows],self.base['label_origin'])
            manual=self.base['label_origin'].astype(bool)
            np.testing.assert_array_equal(rows[manual],np.flatnonzero(manual))
            for c in range(6):self.assertEqual(len(np.unique(rows[self.base['y']==c])),size)
        self.assertTrue(set(small).issubset(set(large)))
        np.testing.assert_array_equal(small,subset_rows(self.base,4,42))

    def test_no_extra_input_or_excess_volume_is_rejected(self):
        for size in [2,13]:
            with self.assertRaises(ValueError):subset_rows(self.base,size,42)

    def test_frozen_routes_evaluate_control_aliases_once(self):
        from campaign import evaluation_routes
        self.assertEqual(evaluation_routes(dict(main={'seed42_n50':{'control':'same'}},
            volumes={'seed42_n50':{'control_alias':'same','pseudo':'new'}})),{'same':'original_full30','new':'original_full30'})


if __name__=='__main__':unittest.main()
