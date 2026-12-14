import unittest

import h5py
import numpy as np
import SimpleITK as sitk

from core.io import read_json
from core.spatial import image_affine
from tests import FileTestCase
from ultrasound.probability import frame_key, fuse_on_grid
from ultrasound.segmentation import export_masks


class ProbabilityGridTests(FileTestCase):
    def make_run(self, *, rotated=False):
        run = self.root/'run'
        run.mkdir()
        reference = sitk.GetImageFromArray(np.ones((5, 5, 5), np.uint8))
        if rotated:
            reference.SetOrigin((8., 16., 32.))
            reference.SetSpacing((.5, 2., 4.))
            reference.SetDirection((0., -1., 0., 1., 0., 0., 0., 0., 1.))
        sitk.WriteImage(reference, str(run/'volume_B.mha'))
        sitk.WriteImage(reference, str(run/'coverage_B.mha'))
        records = []
        for source in ('a'*64, 'b'*64):
            plane = np.eye(4)
            plane[:3, 3] = [0, 1, 2]
            records.append(dict(source_sha256=source, sweep_id=2, frame_id=599,
                                image_shape_vu=[5, 5], first_valid_row=1,
                                T_W_from_cropped_pixel=image_affine(reference) @ plane))
        return run, reference, records

    def write_predictions(self, name, record, *, label='thyroid', value=1., state='labeled', ids=None):
        path = self.root/f'{name}.h5'
        ids = ids if ids is not None else [record['frame_id']]
        pixels = np.zeros((len(ids), 5, 5), np.float32)
        pixels[:, 2, 2] = value
        with h5py.File(path, 'x') as file:
            file.attrs.update(source_sha256=record['source_sha256'], sweep_id=record['sweep_id'],
                              label=label, first_valid_row=1, threshold=.75,
                              source='synthetic label fixture', validation_status='synthetic_reference')
            file['frame_id'] = ids
            file['probability'] = pixels
            file['label_state'] = np.asarray([state]*len(ids), dtype=h5py.string_dtype())
        return path

    def test_composite_identity_keeps_both_599_and_ignores_unselected_frame(self):
        run, _, records = self.make_run()
        a = self.write_predictions('a', records[0], ids=[599, 600])
        b = self.write_predictions('b', records[1], value=.2)
        structures = fuse_on_grid(run, [a, b], records, self.root/'fused')
        probability = sitk.GetArrayFromImage(sitk.ReadImage(str(self.root/'fused/thyroid_probability.mha')))
        self.assertAlmostEqual(probability[2, 2, 2], .6)
        report = read_json(self.root/'fused/fusion.json')['classes']['thyroid']
        self.assertEqual([frame_key(row) for row in report['used_frames']], [frame_key(r) for r in records])
        self.assertEqual(report['foreground_voxels'], 0)
        self.assertEqual(read_json(structures)['structures']['thyroid']['status'], 'empty_in_coverage')
        with self.assertRaisesRegex(ValueError, '联合标识重复'):
            fuse_on_grid(run, [a], [records[0], records[0]], self.root/'duplicate')
        with self.assertRaisesRegex(ValueError, '联合标识重复'):
            fuse_on_grid(run, [a, a], records, self.root/'duplicate-label')

    def test_missing_unreviewed_and_low_confidence_do_not_dilute_but_reviewed_empty_does(self):
        run, _, records = self.make_run()
        positive = self.write_predictions('positive', records[0])
        cases = [('absent', None, 1., 1.), ('missing', 'missing', 1., 1.),
                 ('unreviewed', 'unreviewed', 1., 1.), ('low', 'low_confidence', 1., 1.),
                 ('empty', 'reviewed_empty', .5, 2.)]
        for name, state, expected, expected_weight in cases:
            with self.subTest(name=name):
                inputs = [positive]
                if state:
                    inputs.append(self.write_predictions(name, records[1], value=0., state=state))
                folder = self.root/name
                fuse_on_grid(run, inputs, records, folder)
                p = sitk.GetArrayFromImage(sitk.ReadImage(str(folder/'thyroid_probability.mha')))
                w = sitk.GetArrayFromImage(sitk.ReadImage(str(folder/'thyroid_weight.mha')))
                self.assertEqual(p[2, 2, 2], expected)
                self.assertEqual(w[2, 2, 2], expected_weight)
                report = read_json(folder/'fusion.json')['classes']['thyroid']
                self.assertEqual(report['foreground_voxels'], int(expected >= .75))
                self.assertEqual(report['absent_or_skipped_frames'], int(state != 'reviewed_empty'))

    def test_rotated_anisotropic_grid_and_3d_mask_share_per_class_interface(self):
        run, reference, records = self.make_run(rotated=True)
        # 第二份切片在 z=3，使两类覆盖独立且两层仍允许重叠。
        records[1]['T_W_from_cropped_pixel'][:3, 3] += image_affine(reference)[:3, 2]
        inputs = [self.write_predictions('thyroid-a', records[0]),
                  self.write_predictions('thyroid-b', records[1]),
                  self.write_predictions('nodule', records[0], label='nodule')]
        path = fuse_on_grid(run, inputs, records, self.root/'fusion')
        result = read_json(path)
        masks, coverages, probabilities = {}, {}, {}
        for label in ('thyroid', 'nodule'):
            rec = result['structures'][label]
            masks[label] = path.parent/rec['mask']
            coverages[label] = self.root/'fusion'/f'{label}_coverage.mha'
            probabilities[label] = self.root/'fusion'/f'{label}_probability.mha'
            image = sitk.ReadImage(str(masks[label]))
            self.assertTrue(image.IsSameImageGeometryAs(reference))
            self.assertTrue(sitk.GetArrayFromImage(image)[2, 2, 2])
            np.testing.assert_allclose(rec['center_xyz_mm'][:2], reference.TransformIndexToPhysicalPoint((2, 2, 2))[:2])
        self.assertGreater(result['structures']['thyroid']['observed_voxels'],
                           result['structures']['nodule']['observed_voxels'])
        direct = export_masks(run, masks, 'synthetic 3D labels', self.root/'direct', branch='B',
                              coverage_paths=coverages, probability_paths=probabilities)
        direct_records = read_json(direct)['structures']
        for label in ('thyroid', 'nodule'):
            direct_coverage = sitk.ReadImage(str(direct.parent/direct_records[label]['coverage']))
            fused_coverage = sitk.ReadImage(str(path.parent/result['structures'][label]['coverage']))
            np.testing.assert_array_equal(sitk.GetArrayFromImage(direct_coverage), sitk.GetArrayFromImage(fused_coverage))
            self.assertEqual(direct_records[label]['voxel_volume_mm3'], result['structures'][label]['voxel_volume_mm3'])

    def test_missing_class_is_unobserved_and_invalid_inputs_fail(self):
        run, reference, records = self.make_run()
        missing = self.write_predictions('missing', records[0], state='missing', value=0.)
        path = fuse_on_grid(run, [missing], records, self.root/'unknown')
        rec = read_json(path)['structures']['thyroid']
        self.assertEqual(rec['status'], 'unobserved')
        self.assertEqual(rec['observed_voxels'], 0)
        self.assertNotIn('stl', rec)
        bad = self.write_predictions('bad-empty', records[0], state='reviewed_empty')
        with self.assertRaisesRegex(ValueError, '空标签'):
            fuse_on_grid(run, [bad], records, self.root/'bad-empty')
        bad_probability = self.write_predictions('bad-probability', records[0], value=np.nan)
        with self.assertRaisesRegex(ValueError, '有限值'):
            fuse_on_grid(run, [bad_probability], records, self.root/'bad-probability')
        mismatched = sitk.Image(reference)
        mismatched.SetOrigin((1., 0., 0.))
        sitk.WriteImage(mismatched, str(run/'bad-coverage.mha'))
        with self.assertRaisesRegex(ValueError, '物理网格'):
            fuse_on_grid(run, [missing], records, self.root/'bad-grid', coverage_path=run/'bad-coverage.mha')
        with self.assertRaisesRegex(ValueError, '二值'):
            export_masks(run, {'thyroid': np.ones((1, 1, 1))}, 'bad', self.root/'bad-mask', branch='B')

    def test_fractional_linear_weights_keep_grayscale_unknown_voxel_unknown(self):
        run = self.root/'fractional'
        run.mkdir()
        reference = sitk.GetImageFromArray(np.ones((2, 2, 2), np.uint8))
        sitk.WriteImage(reference, str(run/'volume_B.mha'))
        coverage = np.ones((2, 2, 2), np.uint8)
        coverage[0, 0, 0] = 0
        from core.io import write_image
        write_image(run/'coverage_B.mha', coverage, reference)
        matrix = np.eye(4)
        matrix[:3, 3] = [.25, .5, .75]
        record = dict(source_sha256='a'*64, sweep_id=2, frame_id=599, first_valid_row=1,
                      image_shape_vu=[2, 1], T_W_from_cropped_pixel=matrix)
        path = self.root/'single.h5'
        with h5py.File(path, 'x') as file:
            file.attrs.update(source_sha256=record['source_sha256'], sweep_id=2, label='thyroid',
                              first_valid_row=1, threshold=.5, source='synthetic single pixel',
                              validation_status='synthetic_reference')
            file['frame_id'] = [599]
            file['probability'] = np.ones((1, 2, 1), np.float32)
        result = fuse_on_grid(run, [path], [record], self.root/'fractional-output')
        folder = result.parent.parent
        weight = sitk.GetArrayFromImage(sitk.ReadImage(str(folder/'thyroid_weight.mha')))
        # 一个像素位于体素内 (1/4,1/2,3/4)，八个解析权重分母为 32。
        np.testing.assert_array_equal(weight, np.array([[[3, 1], [3, 1]], [[9, 3], [9, 3]]])/32)
        probability = sitk.GetArrayFromImage(sitk.ReadImage(str(folder/'thyroid_probability.mha')))
        np.testing.assert_array_equal(probability, coverage)
        self.assertTrue(read_json(result)['structures']['thyroid']['touches_unknown'])


if __name__ == '__main__':
    unittest.main()
