import subprocess
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import SimpleITK as sitk

from ultrasound.geometry import ImageGeometry
from ultrasound.openhrf import Sweep
from ultrasound.plus import reconstruct_plus
from ultrasound.plus_multisegment_regression import read_sequence


class PlusReconstructionTests(unittest.TestCase):
    def setUp(self):
        outputs = Path(__file__).resolve().parents[1]/'outputs'
        outputs.mkdir(exist_ok=True)
        self.root = Path(self.enterContext(TemporaryDirectory(prefix='plus-interface-tests-', dir=outputs)))
        self.out = self.root/'run'
        self.selected = np.array([True, False, True])
        poses = np.repeat(np.eye(4)[None], 3, axis=0)
        poses[1, :3, 3] = 10000  # 留出帧不能扩大网格。
        poses[2, 2, 3] = 1
        self.matrices = poses.copy()

        def batches():
            yield 0, np.arange(18, dtype=np.float32).reshape(3, 2, 3)

        self.sweep = Sweep(np.arange(3), 0, np.array([0., 0.1, 0.2]), ImageGeometry((2, 3), np.eye(4)),
                           poses, np.array(['ok']*3, dtype='U20'), batches, {})
        self.gray = np.ones((2, 2, 3), dtype=np.float32)
        self.weight = np.ones((2, 2, 3), dtype=np.uint16)
        self.origin = (0., 0., 0.)
        self.spacing = (1., 1., 1.)
        self.direction = np.eye(3).ravel().tolist()
        self.produce_outputs = True
        self.log = 'PLUS 2.9.0.test\nNumber of frames added to the volume: 2 out of 2\n'

    def fake_plus(self, args, *, stdout, stderr, cwd, check):
        stdout.write(self.log.encode('ascii'))
        if self.produce_outputs:
            for name, array in (('volume_B.mha', self.gray), ('weight_B.mha', self.weight)):
                image = sitk.GetImageFromArray(array)
                image.SetOrigin(self.origin)
                image.SetSpacing(self.spacing)
                image.SetDirection(self.direction)
                sitk.WriteImage(image, str(cwd/name))

    def run_reconstruction(self, selected=None, matrices=None, spacing=1.):
        return reconstruct_plus(self.root/'VolumeReconstructor.exe', self.out, self.sweep,
                                self.selected if selected is None else selected,
                                self.matrices if matrices is None else matrices, spacing)

    def test_selected_only_grid_fixed_settings_files_and_sequence(self):
        with patch('ultrasound.plus.subprocess.run', side_effect=self.fake_plus) as process:
            grid, volume, support, meta = self.run_reconstruction()
        self.assertEqual(process.call_count, 1)
        self.assertEqual(grid.size, (3, 2, 2))
        np.testing.assert_array_equal(grid.origin, [0, 0, 0])
        np.testing.assert_array_equal(volume, self.gray)
        np.testing.assert_array_equal(support, self.weight > 0)
        self.assertEqual(meta['settings']['Interpolation'], 'LINEAR')
        self.assertEqual(meta['settings']['CompoundingMode'], 'MEAN')
        self.assertEqual(meta['settings']['FillHoles'], 'OFF')
        self.assertEqual(meta['fused_frames'], 2)
        self.assertEqual(meta['version'], '2.9.0.test')
        for key, name in (('grayscale', 'volume_B.mha'), ('weight', 'weight_B.mha'),
                          ('interpolation_support', 'coverage_B.mha'), ('direct_sampling', 'direct_sampling_B.mha')):
            self.assertEqual(meta['files'][key], name)
            self.assertTrue((self.out/name).is_file())
        header, pixels = read_sequence(self.out/'tracked_frames.mha')
        self.assertEqual([header[f'Seq_Frame{j:04d}_SourceFrameId'] for j in range(2)], ['0', '2'])
        np.testing.assert_array_equal(pixels[:, 0, 0], [0, 12])

    def test_unselected_invalid_pose_and_time_do_not_block_valid_frames(self):
        self.sweep.end_poses[1] = np.nan
        self.sweep.times[1] = np.nan
        self.sweep.reasons[1] = 'missing_pose'
        self.matrices[1] = np.nan
        with patch('ultrasound.plus.subprocess.run', side_effect=self.fake_plus):
            grid, _, _, _ = self.run_reconstruction()
        self.assertEqual(grid.size, (3, 2, 2))

    def test_reject_invalid_selection_before_launch(self):
        for selected in (np.array([0, 2]), np.array([1, 0, 1]), np.array([[True, False, True]]),
                         np.array([True, False]), np.zeros(3, dtype=bool)):
            with self.subTest(selected=selected), patch('ultrasound.plus.subprocess.run') as process:
                with self.assertRaises(ValueError):
                    self.run_reconstruction(selected=selected)
                process.assert_not_called()
        self.assertFalse(self.out.exists())

    def test_reject_empty_source(self):
        self.sweep = replace(self.sweep, ids=np.array([], dtype=int))
        with self.assertRaisesRegex(ValueError, '源帧不能为空'):
            self.run_reconstruction(selected=np.array([], dtype=bool))

    def test_reject_nonpositive_nonfinite_or_nonscalar_spacing(self):
        for spacing in (0, -1, np.nan, np.inf, -np.inf, [1, 1, 1]):
            with self.subTest(spacing=spacing), patch('ultrasound.plus.subprocess.run') as process:
                with self.assertRaisesRegex(ValueError, '有限正标量'):
                    self.run_reconstruction(spacing=spacing)
                process.assert_not_called()

    def test_reject_selected_invalid_pose_or_time(self):
        for field in ('end_poses', 'times', 'reasons'):
            original = getattr(self.sweep, field).copy()
            getattr(self.sweep, field)[0] = 'missing_pose' if field == 'reasons' else np.nan
            with self.subTest(field=field), patch('ultrasound.plus.subprocess.run') as process:
                with self.assertRaisesRegex(ValueError, '有效位姿'):
                    self.run_reconstruction()
                process.assert_not_called()
            setattr(self.sweep, field, original)

    def test_reject_nonrigid_pose_or_degenerate_pixel_transform(self):
        self.sweep.end_poses[0, 0, 0] = 2
        with self.assertRaisesRegex(ValueError, '刚体变换'):
            self.run_reconstruction()
        self.sweep.end_poses[0, 0, 0] = 1
        for value in (0., np.nan):
            self.matrices[0, 0, 0] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.run_reconstruction()

    def test_reject_mismatched_frame_arrays(self):
        with self.assertRaisesRegex(ValueError, '逐一对应'):
            self.run_reconstruction(matrices=self.matrices[:2])

    def test_missing_executable_raises_and_logs_without_volume(self):
        with self.assertRaisesRegex(RuntimeError, 'PLUS 执行失败'):
            self.run_reconstruction()
        self.assertTrue((self.out/'plus.log').is_file())
        self.assertFalse((self.out/'volume_B.mha').exists())
        self.assertFalse((self.out/'coverage_B.mha').exists())

    def test_nonzero_exit_raises_without_fallback(self):
        with patch('ultrasound.plus.subprocess.run', side_effect=subprocess.CalledProcessError(3, 'PLUS')):
            with self.assertRaisesRegex(RuntimeError, 'PLUS 执行失败'):
                self.run_reconstruction()
        self.assertFalse((self.out/'volume_B.mha').exists())

    def test_reject_missing_version_or_wrong_frame_counts(self):
        for log in ('Number of frames added to the volume: 2 out of 2\n',
                    'PLUS 2.9.0.test\n', 'PLUS 2.9.0.test\nNumber of frames added to the volume: 1 out of 2\n'):
            self.log = log
            with self.subTest(log=log), patch('ultrasound.plus.subprocess.run', side_effect=self.fake_plus):
                with self.assertRaises(ValueError):
                    self.run_reconstruction()

    def test_reject_missing_output_files(self):
        self.produce_outputs = False
        with patch('ultrasound.plus.subprocess.run', side_effect=self.fake_plus):
            with self.assertRaisesRegex(ValueError, '未生成灰度或累积权重'):
                self.run_reconstruction()

    def test_reject_mismatched_output_grid(self):
        for field, value in (('origin', (3., 0., 0.)), ('spacing', (2., 1., 1.)),
                             ('direction', [-1., 0, 0, 0, -1, 0, 0, 0, 1])):
            original = getattr(self, field)
            setattr(self, field, value)
            with self.subTest(field=field), patch('ultrasound.plus.subprocess.run', side_effect=self.fake_plus):
                with self.assertRaisesRegex(ValueError, '输出网格'):
                    self.run_reconstruction()
            setattr(self, field, original)

    def test_reject_nonfinite_gray_or_invalid_weights(self):
        for field, value in (('gray', np.nan), ('weight', np.nan), ('weight', -1.), ('weight', 0.)):
            original = getattr(self, field)
            setattr(self, field, np.full((2, 2, 3), value, dtype=np.float32))
            with self.subTest(field=field, value=value), patch('ultrasound.plus.subprocess.run', side_effect=self.fake_plus):
                with self.assertRaises(ValueError):
                    self.run_reconstruction()
            setattr(self, field, original)


if __name__ == '__main__':
    unittest.main()
