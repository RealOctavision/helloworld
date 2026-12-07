"""Small regression checks for the new metric aggregation, not model validation."""
import unittest
from build_scorecard import metrics


class MetricsTest(unittest.TestCase):
    def test_natural_macro_includes_absent_class(self):
        m = metrics([[8, 2, 0], [1, 1, 0], [0, 0, 0]])
        self.assertAlmostEqual(m['macro_f1_pct'], 100 * (16/19 + 2/5) / 3)
        self.assertEqual(m['support'], [10, 2, 0])
        self.assertAlmostEqual(m['accuracy_pct'], 75)

    def test_incoming_false_positives_are_retained(self):
        m = metrics([[9, 1], [3, 7]])
        self.assertEqual(m['fp'], [3, 1])
        self.assertAlmostEqual(m['precision'][0], .75)
        self.assertAlmostEqual(m['f1'][0], 18/22)

    def test_empty_and_invalid_counts_fail(self):
        for cm in ([], [[0, 0], [0, 0]], [[1, -1], [0, 2]], [[1, 2]], [[1.2]]):
            with self.assertRaises(ValueError):
                metrics(cm)


if __name__ == '__main__':
    unittest.main()
