import unittest

import numpy as np
from scipy import ndimage as ndi

from ultrasound.gland_compensation import compensate_gland


class CompensationTests(unittest.TestCase):
    def setUp(self):
        self.spacing = (.2, .2, .25)
        y, x = np.indices((80, 80))
        self.mask = np.broadcast_to(np.hypot(y-40, x-40) < 18, (21, 80, 80)).copy()
        # Left edge already aligned, with missing tissue on the right.
        target = np.hypot(y-40, x-43) < 21
        self.image = np.broadcast_to(target * 100, self.mask.shape).astype('uint8')

    def test_local_extension_follows_visible_edge_and_keeps_input(self):
        original = self.mask.copy()
        candidate = compensate_gland(self.image, self.mask, self.spacing)
        np.testing.assert_array_equal(original, self.mask)
        added = candidate & ~original
        self.assertTrue(added[:, :, 50:].any())
        self.assertFalse(added[:, :, :30].any())
        self.assertFalse(added[self.image == 0].any())
        distances = ndi.distance_transform_edt(~original[0], sampling=self.spacing[1::-1])
        self.assertLessEqual(distances[added.any(axis=0)].max(), .36)
        self.assertTrue(candidate[original].all())
        self.assertEqual(ndi.label(candidate)[1], 1)

    def test_empty_uniform_and_aligned_edges_do_not_expand(self):
        zero = np.zeros_like(self.image)
        for image, mask in [(self.image, zero), (zero, self.mask),
                            (self.mask.astype('uint8') * 100, self.mask)]:
            pred = compensate_gland(image, mask, self.spacing)
            np.testing.assert_array_equal(pred, mask)
            self.assertEqual(pred.dtype, bool)

    def test_preserve_empty_sections_tiny_focus_and_separate_components(self):
        self.mask[:3] = False
        self.mask[1, 40, 40] = True
        self.mask[10, 7, 7] = True
        result = compensate_gland(self.image, self.mask, self.spacing)
        indices = [0, 1, 2, 10]
        np.testing.assert_array_equal(result[indices], self.mask[indices])
        self.assertTrue(result[self.mask].all())

    def test_native_xyz_spacing_and_memory_layout(self):
        image = self.image[:, ::2, :]
        mask = self.mask[:, ::2, :].astype('uint8')
        first = compensate_gland(image, mask, (.2, .4, .25))
        second = compensate_gland(image.transpose(0, 2, 1), mask.transpose(0, 2, 1), (.4, .2, .25))
        self.assertTrue(first.sum() > mask.sum())
        np.testing.assert_array_equal(first, second.transpose(0, 2, 1))

    def test_validation(self):
        with self.assertRaises(ValueError):
            compensate_gland(self.image, self.mask[1:], self.spacing)
        with self.assertRaises(ValueError):
            compensate_gland(self.image.astype(float), self.mask, self.spacing)
        for spacing in [(1, 1), (1, 0, 1), (1, np.nan, 1)]:
            with self.assertRaises(ValueError):
                compensate_gland(self.image, self.mask, spacing)


if __name__ == '__main__':
    unittest.main()
