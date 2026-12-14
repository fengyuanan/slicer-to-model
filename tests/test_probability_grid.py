import inspect
from pathlib import Path
from shutil import copytree
import unittest
from unittest.mock import patch

import h5py
import numpy as np
import SimpleITK as sitk

from core.io import digest, read_json
from core.mesh import field_mesh
from core.spatial import image_affine
from tests import FileTestCase
from ultrasound.probability import frame_key, fuse_on_grid, matching_probability, write_phantom_predictions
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
        with patch('ultrasound.segmentation.field_mesh', wraps=field_mesh) as extract:
            path = fuse_on_grid(run, inputs, records, self.root/'fusion', branch='B', reduction=.5)
        self.assertEqual(extract.call_count, 2)
        result = read_json(path)
        masks, coverages, probabilities, weights = {}, {}, {}, {}
        for label in ('thyroid', 'nodule'):
            rec = result['structures'][label]
            masks[label] = path.parent/rec['mask']
            coverages[label] = self.root/'fusion'/f'{label}_coverage.mha'
            probabilities[label] = self.root/'fusion'/f'{label}_probability.mha'
            weights[label] = self.root/'fusion'/f'{label}_weight.mha'
            image = sitk.ReadImage(str(masks[label]))
            self.assertTrue(image.IsSameImageGeometryAs(reference))
            self.assertTrue(sitk.GetArrayFromImage(image)[2, 2, 2])
            np.testing.assert_allclose(rec['center_xyz_mm'][:2], reference.TransformIndexToPhysicalPoint((2, 2, 2))[:2])
        self.assertGreater(result['structures']['thyroid']['observed_voxels'],
                           result['structures']['nodule']['observed_voxels'])
        with patch('ultrasound.segmentation.field_mesh', wraps=field_mesh) as extract:
            direct = export_masks(run, masks, 'synthetic 3D labels', self.root/'direct', branch='B', reduction=.5,
                                  coverage_paths=coverages, probability_paths=probabilities, weight_paths=weights)
        self.assertEqual(extract.call_count, 2)
        direct_records = read_json(direct)['structures']
        for label in ('thyroid', 'nodule'):
            direct_coverage = sitk.ReadImage(str(direct.parent/direct_records[label]['coverage']))
            fused_coverage = sitk.ReadImage(str(path.parent/result['structures'][label]['coverage']))
            np.testing.assert_array_equal(sitk.GetArrayFromImage(direct_coverage), sitk.GetArrayFromImage(fused_coverage))
            self.assertEqual(direct_records[label]['voxel_volume_mm3'], result['structures'][label]['voxel_volume_mm3'])
        # 单独复制结构目录，按每类字段回读，不依赖原来的概率或覆盖目录。
        for index, structures in enumerate((path, direct)):
            clone = self.root/f'portable-{index}'
            copytree(structures.parent, clone)
            cloned = read_json(clone/'structures.json')
            for label in ('thyroid', 'nodule'):
                for field in ('mask', 'raw_stl', 'stl', 'coverage', 'probability', 'weight', 'provenance'):
                    relative = Path(cloned['structures'][label][field])
                    self.assertFalse(relative.is_absolute())
                    self.assertEqual(digest(clone/relative), digest(structures.parent/relative))
                source = read_json(clone/cloned['structures'][label]['provenance'])
                self.assertEqual(source['source'], cloned['structures'][label]['source'])

    def test_missing_class_is_unobserved_and_invalid_inputs_fail(self):
        run, reference, records = self.make_run()
        missing = self.write_predictions('missing', records[0], state='missing', value=0.)
        path = fuse_on_grid(run, [missing], records, self.root/'unknown')
        rec = read_json(path)['structures']['thyroid']
        self.assertEqual(rec['status'], 'unobserved')
        self.assertEqual(rec['label_status'], 'missing_labels')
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

    def test_no_source_match_is_distinct_from_missing_and_reviewed_empty(self):
        run, _, records = self.make_run()
        for field, wrong in (('source_sha256', 'c'*64), ('sweep_id', 3), ('frame_id', 600)):
            with self.subTest(field=field):
                mismatched = dict(records[0], **{field: wrong})
                path = self.write_predictions(f'wrong-{field}', mismatched)
                out = self.root/f'unmatched-{field}'
                structures = fuse_on_grid(run, [path], records, out, branch='B', reduction=0.)
                rec = read_json(structures)['structures']['thyroid']
                report = read_json(out/'fusion.json')['classes']['thyroid']
                self.assertEqual(rec['status'], 'no_source_match')
                self.assertEqual(report['status'], 'no_source_match')
                self.assertEqual(report['source_matched_frames'], 0)
                self.assertEqual(len(report['unmatched_frames']), 1)
                self.assertEqual(report['used_frames'], [])
        reviewed = self.write_predictions('reviewed', records[0], state='reviewed_empty', value=0.)
        with patch('ultrasound.segmentation.field_mesh', wraps=field_mesh) as extract:
            structures = fuse_on_grid(run, [reviewed], records, self.root/'reviewed')
        self.assertEqual(extract.call_count, 0)
        self.assertEqual(read_json(structures)['structures']['thyroid']['status'], 'empty_in_coverage')

    def test_local_preview_explicit_branch_a_uses_local_transform(self):
        run, _, records = self.make_run()
        (run/'volume_B.mha').rename(run/'volume_A.mha')
        (run/'coverage_B.mha').rename(run/'coverage_A.mha')
        for record in records:
            record['T_local_from_cropped_pixel'] = record.pop('T_W_from_cropped_pixel')
        path = self.write_predictions('local', records[0])
        structures = fuse_on_grid(run, [path], records, self.root/'local', branch='A',
                                  reduction=0., coordinate_frame='local')
        result = read_json(structures)
        self.assertEqual(result['branch'], 'A')
        self.assertEqual(result['coordinate_frame'], 'local')
        self.assertIn('bbox_local_mm', result['structures']['thyroid'])
        self.assertNotIn('bbox_world_mm', result['structures']['thyroid'])

    def test_public_signatures_and_retained_prediction_helpers(self):
        import ultrasound.probability as probability_module
        from ultrasound.phantom import synthetic_sweep

        self.assertFalse(hasattr(probability_module, 'fuse_predictions'))
        for function in (export_masks, fuse_on_grid):
            signature = inspect.signature(function)
            self.assertNotIn('smooth_iterations', signature.parameters)
            self.assertEqual(signature.parameters['branch'].default, 'B')
            self.assertIn('reduction', signature.parameters)
        self.assertEqual(list(inspect.signature(export_masks).parameters)[:4], ['run', 'masks', 'source', 'output'])
        self.assertEqual(list(inspect.signature(fuse_on_grid).parameters)[:4],
                         ['run', 'predictions', 'frame_records', 'output'])
        sweep, _ = synthetic_sweep(3)
        matrices = sweep.end_poses @ sweep.geometry.cropped_affine
        path = self.root/'analytic.h5'
        write_phantom_predictions(path, sweep, matrices, label='nodule')
        with h5py.File(path, 'r') as source:
            pixels = matching_probability(source, 'synthetic_source', sweep.metadata['synthetic_source'],
                                           sweep.sweep_id, sweep.geometry.shape, sweep.geometry.first_row)
            self.assertEqual(pixels.shape, (3, *sweep.geometry.shape))
            with self.assertRaisesRegex(ValueError, '来源'):
                matching_probability(source, 'synthetic_source', 'wrong', sweep.sweep_id,
                                     sweep.geometry.shape, sweep.geometry.first_row)

    def test_3d_mask_probability_and_weight_misalignment_are_rejected(self):
        run, reference, _ = self.make_run(rotated=True)
        shifted = sitk.Image(reference)
        shifted.SetOrigin((9., 16., 32.))
        path = self.root/'shifted.mha'
        sitk.WriteImage(shifted, str(path))
        mask = np.zeros((5, 5, 5), np.uint8)
        mask[2, 2, 2] = 1
        for field in ('mask', 'probability_paths', 'weight_paths'):
            with self.subTest(field=field):
                masks = {'thyroid': path if field == 'mask' else mask}
                options = {} if field == 'mask' else {field: {'thyroid': path}}
                with self.assertRaisesRegex(ValueError, '物理网格'):
                    export_masks(run, masks, 'synthetic fixture', self.root/f'bad-{field}',
                                 branch='B', reduction=0., **options)


if __name__ == '__main__':
    unittest.main()
