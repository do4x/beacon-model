import unittest

from beacon.crohd import measure_counts


class CountMetricTests(unittest.TestCase):
    def test_metric_keeps_zero_ground_truth_in_mae_only(self) -> None:
        metrics = measure_counts({1: 8.0, 51: 4.0, 101: 30.0}, {1: 10, 51: 0, 101: 20})
        self.assertEqual(metrics.frames, 3)
        self.assertAlmostEqual(metrics.mae, 16 / 3)
        self.assertAlmostEqual(metrics.mape_percent, 35)
        self.assertEqual(metrics.zero_gt_frames, 1)

    def test_metrics_require_frame_alignment_and_finite_predictions(self) -> None:
        with self.assertRaisesRegex(ValueError, "Missing ground truth"):
            measure_counts({2: 10.0}, {1: 10})
        with self.assertRaisesRegex(ValueError, "Invalid count"):
            measure_counts({1: float("nan")}, {1: 10})
        self.assertIsNone(measure_counts({1: 0.0}, {1: 0}).mape_percent)
