import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import SimpleITK as sitk

from ultrasound.segthy_continuity import (
    aggregate, choose, evaluate, generate, layer_counts, measure, refine, slice_metrics,
)
from ultrasound.segthy_score import same_grid


class ContinuityTests(unittest.TestCase):
    def test_only_short_supported_gaps_are_filled(self):
        mask = np.zeros((12, 5, 5), dtype=np.uint8)
        mask[0, :3, :3] = 1
        mask[3, 1:4, 1:4] = 1
        mask[7, 1:4, 1:4] = 1
        mask[9, 4, 4] = 1
        result = refine(mask, 0.6, 1.2)
        self.assertEqual(result[1:3].sum(), 8)
        self.assertTrue(result[1:3, 1:3, 1:3].all())
        self.assertFalse(result[4:7].any())
        self.assertFalse(result[8].any())
        self.assertFalse(mask[1:3].any())
        self.assertTrue(result[mask > 0].all())

    def test_tip_limits_use_spacing_and_do_not_wrap(self):
        mask = np.zeros((25, 5, 5), dtype=bool)
        mask[3:20, 2, 2] = True
        mask[5:9, :, :] = True
        refined = refine(mask, 0.5, 1.2)
        self.assertEqual(np.flatnonzero(refined.any(axis=(1, 2))).tolist(), list(range(1, 20)))
        self.assertFalse(refine(mask, 1.0, 1.2)[1].any())
        self.assertTrue(refine(mask, 0.5, 2.4)[0].any())
        self.assertFalse(refine(mask, 0.5, 2.4)[-1].any())

    def test_inference_needs_no_manual_file_and_keeps_geometry(self):
        with TemporaryDirectory(dir=Path.cwd()) as tmp:
            root = Path(tmp)
            folder = root / 'validation'
            folder.mkdir()
            pixels = np.zeros((9, 6, 7), dtype=np.uint8)
            pixels[2:7, 1:4, 1:3] = 1
            pixels[4] = 0
            image = sitk.GetImageFromArray(pixels)
            image.SetSpacing((0.8, 0.9, 0.5))
            image.SetOrigin((1., -3., 7.))
            image.SetDirection((0., -1., 0., 1., 0., 0., 0., 0., 1.))
            sitk.WriteImage(image, str(root / 'case.nii.gz'))
            record = dict(key='case', image='case.nii.gz')
            generate(root, root, folder, [record], {'candidate': 1.2})
            result = sitk.ReadImage(str(folder / 'candidate/case.nii.gz'))
            self.assertTrue(same_grid(result, image))
            self.assertEqual(sitk.GetArrayFromImage(result)[4].sum(), 6)
            self.assertEqual((root / 'case.nii.gz').read_bytes(), (folder / 'baseline/case.nii.gz').read_bytes())
            with self.assertRaises(FileExistsError):
                evaluate(root, root, root, [], 'validation', {})

    def test_empty_disjoint_internal_and_negative_slices(self):
        ref = np.array([1, 1, 1, 1, 1, 0, 1, 1, 0])
        pred = np.array([0, 1, 1, 0, 1, 1, 0, 1, 0])
        common = np.array([0, 1, 0, 0, 1, 0, 0, 1, 0])
        m = slice_metrics(pred, ref, common)
        self.assertEqual((m['positive'], m['negative'], m['false_positive']), (7, 2, 1))
        self.assertEqual((m['missed'], m['empty_missed'], m['disjoint']), (4, 3, 1))
        self.assertEqual((m['internal_runs'], m['internal_slices'], m['longest']), (1, 2, 2))
        self.assertEqual((m['empty_internal_runs'], m['empty_internal_slices'], m['empty_longest']), (1, 1, 1))

    def test_people_weighting_and_undefined_hd95(self):
        ref = np.zeros((4, 2, 2), dtype=bool)
        ref[1:3] = True
        records = []
        for volunteer, pred in [('A', ref), ('A', ref), ('B', np.zeros_like(ref))]:
            metric = measure(pred, ref, (1, 1, 1), layer_counts(pred, ref))
            records.append(dict(volunteer=volunteer, **metric))
        people = aggregate(records, ['volunteer'])
        group, = aggregate(people, [])
        self.assertEqual((group['people'], group['lobes'], group['missing_hd95']), (2, 3, 1))
        self.assertEqual((group['dice'], group['miss_rate'], group['missed']), (0.5, 0.5, 2))
        self.assertEqual((group['max_longest'], group['longest']), (2, 1))
        self.assertIsNone(people[1]['hd95_mm'])

    def test_selection_rejects_test_and_prefers_no_boundary_loss(self):
        base = dict(method='baseline', split='validation', missed=10, miss_rate=.1, empty_miss_rate=.1,
                    false_positive=0, internal_slices=0, dice=.8, iou=.67, missing_hd95=0, hd95_mm=4.)
        small = dict(base, method='extend_1p2', missed=6, miss_rate=.06, empty_miss_rate=.06)
        large = dict(small, method='extend_2p4', missed=1, miss_rate=.01, hd95_mm=4.5)
        self.assertEqual(choose([base, small, large]), small)
        with self.assertRaises(ValueError):
            choose([base, small, dict(large, split='test')])
