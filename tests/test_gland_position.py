import unittest

import numpy as np

from ultrasound.gland_position import (
    _decision, _depth, _measure, _outside_distances, _scores, audit_geometry,
)
from ultrasound.plane_registration import _loft_geometry


class AnchorTests(unittest.TestCase):
    def test_preserve_source_translation_when_anchor_changes(self):
        images = np.zeros((8, 140, 140), dtype=np.uint8)
        images[5] = np.random.default_rng(82).integers(0, 256, (140, 140), dtype=np.uint8)
        images[2] = np.roll(images[5], (-3, -2), axis=(0, 1))
        pair = dict(moving_uv=[70, 70], fixed_uv=[70, 70], applied_uv_px=[-2, -3], search_px=10)
        metrics = dict(ruler_px_per_mm=10, calipers=dict(N_long=[], R_long=[]))
        scores = _scores(images, metrics, pair, np.array([1, 0.4]))
        for row in scores.values():
            self.assertAlmostEqual(row["candidate"], 1)
            self.assertLess(row["B"], 0.2)

    def test_depth_uses_local_taper_and_midline(self):
        geom = dict(long=[10, 20], ax=[10, 20], col=[0, 10, 20], mid=[15, 20, 25],
                    depth=[5, 10, 5], span=10, extent=[20, 20, 20])
        result = _depth(geom, [0, 1, 0], [10, 10, 20], [0, 7, 10], 16)
        self.assertEqual(result["taper"], 0.5)
        self.assertEqual(result["absolute_mm"], 0)

    def test_reject_regression_or_failed_match(self):
        good = dict(check=dict(B=0.6, candidate=0.7))
        source = dict(reasons=[])
        before, after = dict(absolute_mm=0.2), dict(absolute_mm=0.1)
        self.assertEqual(_decision(source, good, before, after, 0.1), [])
        self.assertIn("axial_depth_not_improved", _decision(source, good, before, after, 0.3))
        self.assertIn("rejected_source_match", _decision(dict(reasons=["ambiguous"]), good, before, after, 0.1))
        bad = dict(outer=dict(B=0.3, candidate=0.2))
        self.assertIn("image_check_regressed", _decision(source, bad, before, after, 0.1))

    def test_grid_quantization_and_continuous_boundary(self):
        plane = np.zeros((21, 21), bool)
        plane[5:16, 5:16] = True
        right = _loft_geometry(plane, plane)
        gland = np.broadcast_to(plane, (21, 21, 21))
        signed = np.broadcast_to(2*(np.arange(21)-4.5), plane.shape)
        metrics = dict(grid_step=1, grid_origin=[-10]*3, centers_display_mm=dict(R=[0]*3),
                       axes_mm=dict(R=[10]*3), ruler_px_per_mm=1)
        rows = [_measure(np.array([[15, 10, 10]]), np.array([s, 0, 0]), gland,
                         metrics, right, signed) for s in (0.1, 0.4, 0.6)]
        self.assertEqual([r["outside"] for r in rows], [0, 0, 1])
        self.assertGreater(rows[0]["axial_signed_min_mm"], rows[1]["axial_signed_min_mm"])
        self.assertEqual(rows[2]["continuous_outside"], 1)

    def test_xyz_outside_distance(self):
        gland = np.zeros((50, 50, 50), bool)
        gland[20, 23, 24] = True
        test = _outside_distances(gland, np.array([[20, 20, 20]]), 0.12)
        self.assertAlmostEqual(test["max_mm"], 0.6)

    def test_other_voxelization_is_rejected(self):
        mask = np.zeros((8, 8, 8), bool)
        with self.assertRaisesRegex(ValueError, "changes.npz"):
            audit_geometry(dict(R=mask), {}, mask, {}, {})
