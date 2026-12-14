import unittest
from unittest.mock import patch

import numpy as np
import SimpleITK as sitk

from core.io import read_json, write_image
from tests import FileTestCase
from ultrasound.__main__ import main
from ultrasound.phantom import synthetic_sweep
from ultrasound.geometry import ImageGeometry, calibrated_poses, pose_quaternions, synchronize
from ultrasound.reconstruction import Grid, compound, pixel_positions


class PoseTests(unittest.TestCase):
    def test_identity_and_translation(self):
        identity = np.eye(4)
        calibration = dict(source='synthetic', T_E_from_P=identity, T_P_from_I=identity)
        end_poses = np.stack((identity, identity))
        end_poses[1, :3, 3] = [10, -2, 3]
        poses = calibrated_poses(end_poses, calibration)
        np.testing.assert_array_equal(pixel_positions(poses[0], (2, 3))[1, 2], [2, 1, 0])
        np.testing.assert_array_equal(pixel_positions(poses[1], (2, 3))[1, 2], [12, -1, 3])

    def test_interpolated_quarter_turn_and_meter_to_mm(self):
        # 120° 的末端姿态以等价的负四元数输入，3/4 处应转过 90°。
        quaternions = np.array([[0, 0, 0, 1], [0, 0, -np.sqrt(3) / 2, -0.5]])
        positions_m = np.array([[0, 0, 0], [0.008, -0.004, 0.012]])
        poses, status, _ = synchronize(np.array([0.75]), np.array([0., 1.]), positions_m, quaternions)
        self.assertEqual(status[0], 'ok')
        np.testing.assert_allclose(poses[0, :3, 3], [6, -3, 9])
        np.testing.assert_allclose(pixel_positions(poses[0], (2, 3))[1, 2], [5, -1, 9])

    def test_cropped_pixel_through_noncommuting_calibration_and_back(self):
        image_from_pixel = np.array([[2, 0, 0, -4], [0, 0, -1, 0], [0, 0.5, 0, 1], [0, 0, 0, 1]])
        geometry = ImageGeometry((5, 4), image_from_pixel, first_row=2)
        probe_from_image = np.array([[1, 0, 0, 0], [0, 0, -1, 1], [0, 1, 0, 0], [0, 0, 0, 1]])
        end_from_probe = np.array([[0, -1, 0, 10], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
        world_from_end = np.eye(4)
        world_from_end[:3, 3] = [1, 4, -3]
        calibration = dict(source='synthetic', T_E_from_P=end_from_probe, T_P_from_I=probe_from_image)
        world_from_image = calibrated_poses(world_from_end[None], calibration)[0]
        points = pixel_positions(world_from_image @ geometry.cropped_affine, geometry.active_shape)
        # 裁剪后的 (3,1) 对应原图 (3,3)，在 I 中为 (2,0,2.5) mm。
        world_point = [12.5, 6, -3, 1]
        np.testing.assert_allclose(points[1, 3], world_point[:3])
        np.testing.assert_allclose(np.linalg.inv(world_from_image) @ world_point, [2, 0, 2.5, 1])

    def test_exported_quaternions_stay_continuous_across_missing_frame(self):
        s = np.sqrt(3) / 2
        poses = np.stack([np.eye(4)] * 3)
        poses[0, :2, :2] = [[0.5, s], [-s, 0.5]]
        poses[1] = np.nan
        poses[2, :2, :2] = [[-0.5, s], [-s, -0.5]]
        valid = np.array([True, False, True])
        quaternions = pose_quaternions(poses, valid)
        expected = np.array([[0, 0, -0.5, s], [0, 0, -s, 0.5]])
        sign = -1 if np.dot(quaternions[0], expected[0]) < 0 else 1
        np.testing.assert_allclose(quaternions[valid], sign * expected)
        self.assertTrue(np.isnan(quaternions[1]).all())


class CompoundingTests(unittest.TestCase):
    def test_nearest_and_trilinear_weights_sums_and_means(self):
        grid = Grid(np.zeros(3), (2, 2, 2), 1.)
        matrix = np.eye(4)
        matrix[:3, 3] = [0.25, 0.5, 0.75]
        # 数组顺序为 z、y、x。八个权重的分母均为 32。
        numerators = np.array([[[3, 1], [3, 1]], [[9, 3], [9, 3]]])
        nearest = np.zeros((2, 2, 2))
        nearest[1, 1, 0] = 1
        for method, expected in (('nearest', nearest), ('linear', numerators / 32)):
            with self.subTest(method=method):
                volume, weights, total = compound([(0, np.array([[32.]]))], matrix[None], grid, method)
                np.testing.assert_array_equal(weights, expected)
                np.testing.assert_array_equal(total, expected * 32)
                np.testing.assert_array_equal(volume, (expected > 0) * 32)


class CTResliceTests(FileTestCase):
    def test_off_center_target_and_unobserved_reference(self):
        ct, target, out = self.root / 'ct.mha', self.root / 'mask.mha', self.root / 'scan'
        mask = np.zeros((65, 25, 25), dtype=np.uint8)
        mask[4:11, 6:15, 5:20] = 1
        image = sitk.GetImageFromArray(mask)
        image.SetSpacing((.75, 1.25, 2.))
        image.SetOrigin((40., -50., 12.))
        image.SetDirection((0., -1., 0., 1., 0., 0., 0., 0., 1.))
        sitk.WriteImage(image, str(target))
        write_image(ct, mask * 120, image)
        argv = ['ultrasound', 'demo', '--ct', str(ct), '--ct-mask', f'thyroid={target}',
                '--out', str(out), '--count', '9', '--holdout', '1', '--method', 'nearest']
        with patch('sys.argv', argv):
            main()
        manifest = read_json(out / 'manifest.json')
        truth = sitk.ReadImage(str(out / 'reference_thyroid.mha'))
        expected = sitk.Resample(image, truth, sitk.Transform(), sitk.sitkNearestNeighbor)
        np.testing.assert_array_equal(sitk.GetArrayFromImage(truth), sitk.GetArrayFromImage(expected))
        np.testing.assert_allclose(manifest['ct_target']['center_xyz_mm'], image.TransformIndexToPhysicalPoint((12, 10, 7)))
        fusion = read_json(out / 'fused_A/fusion.json')
        self.assertEqual(set(fusion['used_frame_ids']), set(manifest['used_frames']))
        self.assertEqual(len(fusion['used_frame_ids']), 8)
        ref = fusion['ct_reference']
        self.assertTrue(0 < ref['reference_coverage'] < 1)
        self.assertGreater(ref['observed']['dice'], ref['full_grid']['dice'])
        self.assertTrue((out / 'fused_A/structures/thyroid.stl').is_file())

    def test_misaligned_target_is_rejected(self):
        ct, target = self.root / 'ct.mha', self.root / 'mask.mha'
        image = sitk.GetImageFromArray(np.ones((6, 7, 8), dtype=np.uint8))
        sitk.WriteImage(image, str(ct))
        image.SetOrigin((1., 0., 0.))
        sitk.WriteImage(image, str(target))
        with self.assertRaisesRegex(ValueError, '物理网格'):
            synthetic_sweep(5, ct, ct_mask=('thyroid', target))


if __name__ == '__main__':
    unittest.main()
