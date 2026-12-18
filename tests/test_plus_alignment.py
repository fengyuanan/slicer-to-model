import unittest

import numpy as np
from scipy.ndimage import gaussian_filter, shift

from ultrasound.plus_alignment import evaluate


class AlignmentTests(unittest.TestCase):
    def setUp(self):
        self.image = gaussian_filter(np.random.default_rng(1).random((42, 45, 82)), 1.25)
        self.support = np.ones_like(self.image, dtype=bool)

    def test_tracker_shift_and_missing_observations(self):
        delta = [2, -2, 2]
        support = shift(self.support, delta, order=0)
        moved = shift(self.image, delta, order=0, cval=255)
        row = evaluate(moved, self.image, support, self.support)
        self.assertEqual([row[k] for k in ['dz_mm', 'dy_mm', 'dx_mm']], delta)
        self.assertEqual(row['mae_after'], 0)
        self.assertIsNone(row['landmark_rms_mm'])

    def test_loss_of_test_support_is_reported(self):
        delta = [2, -2, 4]
        support = shift(self.support, delta, order=0)
        moved = shift(self.image, delta, order=0, cval=255)
        row = evaluate(moved, self.image, support, self.support)
        self.assertEqual(row['status'], 'insufficient_common_test')
        self.assertNotIn('mae_after', row)

    def test_test_region_does_not_guide_registration(self):
        moved = self.image.copy()
        moved[:, :, :40] = shift(self.image, [2, 0, 0], order=0)[:, :, :40]
        row = evaluate(moved, self.image, self.support, self.support)
        self.assertEqual(row['dz_mm'], 2)
        self.assertEqual(row['mae_before'], 0)
        self.assertGreater(row['mae_after'], 0)

    def test_no_common_support_is_not_zero_error(self):
        row = evaluate(self.image, self.image, self.support, ~self.support)
        self.assertEqual(row['status'], 'no_overlap')
        self.assertNotIn('mae_after', row)
