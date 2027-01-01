import unittest

import numpy as np

from ultrasound.segmentation_refine import estimate_focus, refine_gland, refine_nodule


class GlandTests(unittest.TestCase):
    def test_edges_relocate_pixels_without_shrinking_or_losing_small_sections(self):
        y, x = np.indices((80, 80))
        disk = np.hypot(y-40, x-40) < 20
        mask = np.broadcast_to(disk, (24, 80, 80)).copy()
        mask[:3] = False
        mask[1, 40, 40] = True
        mask[5, 3, 3] = True
        before = mask.copy()
        tissue = np.hypot(y-40, x-43) < 20
        image = np.broadcast_to(tissue * 120, mask.shape).astype('uint8')
        result = refine_gland(image, mask, (.2, .2, .2))
        np.testing.assert_array_equal(mask, before)
        np.testing.assert_array_equal(result.sum((1, 2)), mask.sum((1, 2)))
        np.testing.assert_array_equal(result[[0, 1, 2, 5]], mask[[0, 1, 2, 5]])
        self.assertGreater((result & tissue).sum(), (mask & tissue).sum())

    def test_empty_and_uniform_input_keep_original(self):
        image = np.zeros((10, 20, 20), dtype='uint8')
        mask = image.copy()
        for value in (0, 1):
            mask[1:8, 4:16, 3:12] = value
            result = refine_gland(image, mask, (.2, .2, .5))
            np.testing.assert_array_equal(result, mask)

    def test_aligned_uint8_and_metric_grid_required(self):
        image = np.zeros((3, 12, 10), dtype='uint8')
        for inputs in [(image, image[1:], (1, 1, 1)), (image, image, (1, 0, 1)),
                       (image.astype(float), image, (1, 1, 1))]:
            with self.assertRaises(ValueError):
                refine_gland(*inputs)


class NoduleTests(unittest.TestCase):
    def test_dark_rim_retains_focus_and_separate_pixel(self):
        y, x = np.indices((80, 80))
        radius = np.hypot(y-40, x-40)
        image = (np.abs(radius-15) > 2).astype('uint8') * 100
        mask = radius < 30
        mask[2, 2] = True
        original = mask.copy()
        candidate, info = refine_nodule(image, mask, 8)
        self.assertEqual(info['status'], 'rim')
        self.assertTrue(candidate[2, 2])
        self.assertTrue(candidate[radius < 12].all())
        self.assertFalse(candidate[40, 65])
        self.assertFalse((candidate & ~mask).any())
        np.testing.assert_array_equal(mask, original)

    def test_ambiguous_or_tiny_candidates_are_retained(self):
        image = np.zeros((80, 80), dtype='uint8')
        mask = image.astype(bool)
        for size, status in [(0, 'empty'), (2, 'small'), (40, 'weak_rim')]:
            mask[20:20+size, 20:20+size] = True
            candidate, info = refine_nodule(image, mask, 8)
            self.assertEqual(info['status'], status)
            np.testing.assert_array_equal(candidate, mask)

    def test_display_estimate_respects_center_and_rejects_unpaired_components(self):
        y, x = np.indices((41, 41))
        disk = np.hypot(y-20, x-20) < 10
        grid = (5, (1, 0, -1), (-4, -4, -4), .2, (41, 41, 41))
        result = estimate_focus(disk, disk, *grid)
        np.testing.assert_allclose(np.argwhere(result).mean(axis=0), [15, 20, 25], atol=.5)
        disk[1, 1] = True
        with self.assertRaises(ValueError):
            estimate_focus(disk, disk, *grid)


if __name__ == '__main__':
    unittest.main()
