import unittest
from dataclasses import replace

import numpy as np
import SimpleITK as sitk

from ultrasound.optimization import PlusBaseline, optimize


class OptimizationTests(unittest.TestCase):
    def setUp(self):
        grayscale = sitk.GetImageFromArray(np.array([[[0, 4], [5, 6]], [[7, 0], [9, 10]]], dtype=np.float32))
        grayscale.SetOrigin((12., -3., 0.25))
        grayscale.SetSpacing((0.3, 0.6, 1.2))
        grayscale.SetDirection((0., -1., 0., 1., 0., 0., 0., 0., 1.))

        support = sitk.Image(grayscale.GetSize(), sitk.sitkUInt8)
        support.CopyInformation(grayscale)
        support[0, 0, 0] = support[1, 0, 0] = 1
        direct = sitk.Image(support)
        direct[1, 0, 0] = 0
        valid = sitk.Image(direct)
        valid[0, 1, 0] = 1
        self.baseline = PlusBaseline(grayscale, support, 'phantom_W', direct_samples=direct, valid_region=valid)

    def test_passthrough_preserves_images_and_grid_for_each_skip_reason(self):
        fields = ('grayscale', 'interpolation_support', 'direct_samples', 'valid_region')
        original = {name: sitk.GetArrayFromImage(getattr(self.baseline, name)) for name in fields}
        cases = (({}, 'disabled'), (dict(enabled=True), 'untrained'),
                 (dict(enabled=True, model_trained=True), 'no_valid_weights'))
        for options, reason in cases:
            with self.subTest(reason=reason):
                result = optimize(self.baseline, **options)
                self.assertEqual(result.skip_reason, reason)
                self.assertEqual(result.enabled, options.get('enabled', False))
                self.assertIs(result.baseline, self.baseline)
                self.assertEqual(result.baseline.coordinate_system, 'phantom_W')
                for name in fields:
                    image = getattr(result.baseline, name)
                    self.assertIs(image, getattr(self.baseline, name))
                    np.testing.assert_array_equal(sitk.GetArrayViewFromImage(image), original[name], strict=True)
                self.assertEqual(result.prediction_mask.GetPixelID(), sitk.sitkUInt8)
                self.assertEqual(result.prediction_mask.GetSize(), (2, 2, 2))
                self.assertEqual(result.prediction_mask.GetOrigin(), (12., -3., 0.25))
                self.assertEqual(result.prediction_mask.GetSpacing(), (0.3, 0.6, 1.2))
                self.assertEqual(result.prediction_mask.GetDirection(), (0., -1., 0., 1., 0., 0., 0., 0., 1.))
                self.assertFalse(sitk.GetArrayViewFromImage(result.prediction_mask).any())

    def test_unknown_observation_stays_unknown_with_positive_support(self):
        baseline = replace(self.baseline, direct_samples=None, valid_region=None)
        result = optimize(baseline)
        self.assertIsNone(result.baseline.direct_samples)
        self.assertIsNone(result.baseline.valid_region)
        self.assertEqual(result.baseline.interpolation_support[1, 0, 0], 1)

    def test_rejects_each_mask_when_its_origin_differs(self):
        misplaced = sitk.Image(self.baseline.interpolation_support)
        misplaced.SetOrigin((0., 0., 0.))
        for field in ('interpolation_support', 'direct_samples', 'valid_region'):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                replace(self.baseline, **{field: misplaced})
