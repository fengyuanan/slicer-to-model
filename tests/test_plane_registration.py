import unittest

import numpy as np
from scipy.ndimage import shift

from ultrasound.plane_registration import estimate_translation, register_p082


class TranslationTests(unittest.TestCase):
    def setUp(self):
        self.image = np.random.default_rng(82).normal(size=(161, 161))
        self.center = (80, 80)

    def match(self, moving):
        return estimate_translation(self.image, moving, self.center, self.center, 10)

    def test_direction_brightness_and_scale(self):
        moving = shift(self.image, [-6, 4], order=1)
        result = self.match(3*moving+27)
        self.assertEqual(result["applied_uv_px"], [-4, 6])
        self.assertAlmostEqual(result["check_candidate"], 1)

    def test_flat_texture(self):
        result = self.match(np.ones_like(self.image))
        self.assertEqual(result["applied_uv_px"], [0, 0])
        self.assertIn("insufficient_fit_texture_or_support", result["reasons"])

    def test_periodic_texture(self):
        self.image = np.tile(self.image[:, :7], (1, 23))
        self.assertIn("ambiguous_peak", self.match(self.image)["reasons"])

    def test_search_boundary(self):
        result = self.match(shift(self.image, [0, 10], order=1))
        self.assertIn("search_boundary", result["reasons"])
        self.assertEqual(result["applied_uv_px"], [0, 0])

    def test_ring_veto_does_not_refit(self):
        y, x = np.mgrid[-80:81, -80:81]
        moving = np.where(x*x+y*y <= 400, shift(self.image, [0, 4], order=1), self.image)
        result = self.match(moving)
        self.assertEqual(result["candidate_uv_px"], [-4, 0])
        self.assertIn("weak_or_worse_annulus", result["reasons"])
        self.assertEqual(result["applied_uv_px"], [0, 0])


class DisplayTests(unittest.TestCase):
    def setUp(self):
        images = np.zeros((8, 400, 780), dtype=np.uint8)
        rng = np.random.default_rng(82)
        images[2:4] = rng.integers(0, 256, size=images[2:4].shape, dtype=np.uint8)
        images[5] = np.roll(images[2], (3, -2), axis=(0, 1))
        images[6] = np.roll(images[3], (-1, 4), axis=(0, 1))
        frames = dict(R_long=3, R_focus=3, R_ax=4, R_focus_ax=4, N_long=6, N_ax=7)
        mask = np.zeros(images.shape[1:], bool)
        mask[150:251, 350:451] = True
        self.evidence = dict.fromkeys(frames, mask)
        self.evidence["images"] = images
        self.metrics = dict(frame_index=frames, ruler_px_per_mm=10, calipers=dict.fromkeys(frames, []),
                            centers_display_mm=dict(R=[1, 2, 3], N=[1, 2, 3]),
                            axes_mm=dict(R=[10, 20, 30]))

    def test_display_axes_and_homogeneous_transform(self):
        result = register_p082(self.evidence, self.metrics)
        np.testing.assert_allclose(result["delta_mm"], [.4, .6, -.6])
        matrix = np.array(result["T_display_after_from_before_N"])
        np.testing.assert_allclose(matrix @ [1, 2, 3, 1], [1.4, 2.6, 2.4, 1])
        self.assertIsNone(result["absolute_3d_error_mm"])

    def test_only_longitudinal_is_accepted(self):
        self.evidence["images"][6] = 0
        result = register_p082(self.evidence, self.metrics)
        np.testing.assert_allclose(result["after_mm"], [1, 2.6, 2.4])
        self.assertTrue(result["pairs"]["ax"]["reasons"])

    def test_mismatched_baseline(self):
        self.metrics["centers_display_mm"]["N"] = [1, 2, 4]
        with self.assertRaisesRegex(ValueError, "上轮中心"):
            register_p082(self.evidence, self.metrics)


if __name__ == "__main__":
    unittest.main()
