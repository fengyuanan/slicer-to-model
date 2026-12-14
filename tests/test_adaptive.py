import unittest
from unittest.mock import patch

import h5py
import numpy as np
import SimpleITK as sitk
from PIL import Image

from core.io import read_json, write_json
from tests import FileTestCase
from ultrasound.__main__ import main
from ultrasound.geometry import calibrated_poses
from ultrasound.delivery import export_package
from ultrasound.evaluation import check_calibration
from ultrasound.phantom import synthetic_sweep
from ultrasound.pipeline import run
from ultrasound.probability import fuse_predictions
from ultrasound.reconstruction import Grid, KernelConfig, VolumeAccumulator, compound


class AdaptiveKernelTests(FileTestCase):
    def setUp(self):
        super().setUp()
        self.grid = Grid(np.zeros(3), (7, 7, 7), 1.)
        self.matrix = np.eye(4)
        self.matrix[:3, 3] = [3, 3, 3]

    def test_anisotropic_kernel_has_finite_support_and_preserves_constant(self):
        config = KernelConfig(normal_radius_mm=2., in_plane_radius_mm=0.75)
        volume, weights, _ = compound([(0, np.array([[8.]]))], self.matrix[None], self.grid, 'kernel', kernel=config)
        self.assertEqual(np.count_nonzero(weights), 3)
        np.testing.assert_allclose(weights[2:5, 3, 3], [0.75, 1., 0.75])
        np.testing.assert_array_equal(volume[weights > 0], 8.)
        self.assertEqual(weights[3, 3, 2], 0.)

    def test_rotating_slice_rotates_kernel_support(self):
        config = KernelConfig(normal_radius_mm=2., in_plane_radius_mm=0.75)
        data = [(0, np.array([[8.]]))]
        _, original, _ = compound(data, self.matrix[None], self.grid, 'kernel', kernel=config)
        self.matrix[:3, :3] = [[0, 0, 1], [0, 1, 0], [-1, 0, 0]]
        _, rotated, _ = compound(data, self.matrix[None], self.grid, 'kernel', kernel=config)
        np.testing.assert_allclose(rotated, original.transpose(2, 1, 0))

    def test_spacing_changes_radius_with_limits_and_duplicate_frames(self):
        state = VolumeAccumulator(self.grid, 'adaptive')
        first = state.update(np.ones((1, 1)), self.matrix)
        moved = self.matrix.copy()
        moved[2, 3] += 2
        second = state.update(np.ones((1, 1)), moved)
        duplicate = state.update(np.ones((1, 1)), moved)
        self.assertEqual(first['normal_radius_mm'], 1.5)
        self.assertAlmostEqual(second['normal_radius_mm'], 2.2)
        self.assertEqual(duplicate['normal_radius_mm'], 0.75)

    def test_incremental_batches_match_single_pass_and_zero_is_observed(self):
        matrices = np.stack([self.matrix] * 4)
        matrices[:, 2, 3] = [1., 2.5, 3., 5.]
        images = [(i, np.full((2, 2), i * 2.)) for i in range(4)]
        config = KernelConfig(density_strength=0.5)
        for method in ('nearest', 'linear', 'kernel', 'adaptive'):
            with self.subTest(method=method):
                expected = compound(images, matrices, self.grid, method, kernel=config)
                state = VolumeAccumulator(self.grid, method, config)
                for batch in (images[:2], images[2:]):
                    for index, image in batch:
                        state.update(image, matrices[index])
                for actual, reference in zip(state.result(), expected):
                    np.testing.assert_array_equal(actual, reference)
                zero, weights, _ = compound(images[:1], matrices, self.grid, method)
                self.assertTrue((weights > 0).any())
                self.assertFalse(zero.any())

    def test_combined_calibration_matches_two_stage_noncommuting_chain(self):
        a = self.matrix.copy()
        a[:3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
        b = np.eye(4)
        b[:3, 3] = [-2., 4., 1.]
        poses = self.matrix[None]
        separate = calibrated_poses(poses, dict(source='synthetic', T_E_from_P=a, T_P_from_I=b))
        combined = calibrated_poses(poses, dict(source='synthetic', T_E_from_I=a @ b))
        np.testing.assert_allclose(combined, separate)
        with self.assertRaises(ValueError):
            calibrated_poses(poses, dict(source='synthetic', T_E_from_I=a @ b, T_E_from_P=a, T_P_from_I=b))

    def test_probability_replays_grayscale_kernel_and_density_in_reverse_order(self):
        root = self.root
        sweep, signal = synthetic_sweep(9)
        calibration = dict(source='analytic construction', T_E_from_I=np.eye(4).tolist())
        run(root / 'gray', sweep, calibration, reference=signal, method='adaptive', order='reverse',
            kernel=KernelConfig(edge_strength=0.5, density_strength=0.5))
        fuse_predictions(root / 'gray', root / 'gray/analytic_nodule_frames.h5', root / 'labels')
        gray_weight = sitk.GetArrayFromImage(sitk.ReadImage(str(root / 'gray/weight_A.mha')))
        label_weight = sitk.GetArrayFromImage(sitk.ReadImage(str(root / 'labels/probability_weight.mha')))
        np.testing.assert_array_equal(label_weight, gray_weight)
        manifest = read_json(root / 'gray/manifest.json')
        self.assertEqual(manifest['processing_order_frame_ids'], list(range(8, -1, -1)))
        self.assertEqual(manifest['kernel_config']['edge_strength'], 0.5)
        delivery = export_package(root / 'gray', root / 'labels/structures', root / 'delivery')
        package = read_json(delivery)
        gray = sitk.ReadImage(str(root / 'gray/volume_A.mha'))
        exported = sitk.ReadImage(str(delivery.parent / package['grayscale']))
        self.assertTrue(gray.IsSameImageGeometryAs(exported))
        records = read_json(delivery.parent / package['structures'])
        self.assertTrue((delivery.parent / records['structures']['nodule']['mask']).is_file())
        self.assertTrue((delivery.parent / records['coverage']).is_file())

    def test_partial_probability_keeps_all_grayscale_density_history(self):
        root = self.root
        sweep, signal = synthetic_sweep(7)
        run(root / 'gray', sweep, dict(source='analytic construction', T_E_from_I=np.eye(4).tolist()),
            reference=signal, method='adaptive', kernel=KernelConfig(density_strength=0.8))
        original = root / 'gray/analytic_nodule_frames.h5'
        partial = root / 'partial.h5'
        with h5py.File(original, 'r') as source, h5py.File(partial, 'x') as dest:
            dest.attrs.update(dict(source.attrs))
            for name in ('frame_id', 'frame_time_s', 'probability'):
                dest[name] = source[name][3:4]
        fuse_predictions(root / 'gray', partial, root / 'labels')
        with np.load(root / 'gray/frame_transforms.npz') as transforms:
            matrices = transforms['T_W_from_cropped_pixel']
        meta = read_json(root / 'gray/manifest.json')
        grid = Grid(np.array(meta['grid']['origin_xyz_mm']), tuple(meta['grid']['size_xyz']), 1.)
        expected = VolumeAccumulator(grid, 'adaptive', KernelConfig(density_strength=0.8))
        with h5py.File(root / 'gray/kernel_features.h5', 'r') as features, h5py.File(original, 'r') as labels:
            for index in range(7):
                group = features[str(index)]
                expected.update(labels['probability'][index], matrices[index], accumulate=index == 3,
                    radii=(group.attrs['normal_radius_mm'], group['in_plane_radius_mm'][()]))
        actual = sitk.GetArrayFromImage(sitk.ReadImage(str(root / 'labels/probability_weight.mha')))
        np.testing.assert_array_equal(actual, expected.weight)

    def test_independent_reference_counts_and_coordinate_point_errors(self):
        root = self.root
        prediction = np.zeros((1, 3, 4), np.float32)
        prediction[0, 1, 1:3] = 1
        with h5py.File(root / 'predictions.h5', 'x') as dest:
            dest.attrs.update(source_sha256='fixture', sweep_id=0, first_valid_row=0,
                              label='nodule', threshold=0.5)
            dest['frame_id'] = [5]
            dest['probability'] = prediction
        mask = np.zeros((3, 4), np.uint8)
        mask[1, 2:4] = 255
        Image.fromarray(mask).save(root / 'reference.png')
        reference = dict(source='independent synthetic annotation fixture', source_sha256='fixture',
                         sweep_id=0, first_valid_row=0, label='nodule',
                         frames=[dict(frame_id=5, mask='reference.png')])
        write_json(root / 'reference.json', reference)
        argv = ['ultrasound', 'evaluate', str(root / 'predictions.h5'),
                '--reference', str(root / 'reference.json'), '--out', str(root / 'evaluation')]
        with patch('sys.argv', argv):
            main()
        result = read_json(root / 'evaluation/evaluation.json')
        self.assertEqual(result['dice_micro'], 0.5)
        self.assertEqual(result['precision'], 0.5)
        self.assertEqual(result['recall'], 0.5)
        self.assertIn('Dice 0.5 | IoU', self.console.getvalue())
        self.assertNotIn('per_frame', self.console.getvalue())
        sweep, _ = synthetic_sweep(3)
        matrix = sweep.end_poses[1] @ sweep.geometry.image_from_pixel
        known = (matrix @ [28, 22, 0, 1])[:3] + [0, 0, 2]
        points = dict(source='independent synthetic spatial fixture',
                      points=[dict(frame_id=1, pixel_uv=[28, 22], world_xyz_mm=known.tolist())])
        write_json(root / 'points.json', points)
        check = check_calibration(sweep, dict(source='known geometry', T_E_from_I=np.eye(4).tolist()),
                                  root / 'points.json', root / 'calibration')
        self.assertAlmostEqual(check['rms_error_mm'], 2.)


if __name__ == '__main__':
    unittest.main()
