import unittest
from unittest.mock import patch

import h5py
import numpy as np
from PIL import Image

from core.io import read_json, write_json
from tests import FileTestCase
from ultrasound.__main__ import main
from ultrasound.geometry import calibrated_poses
from ultrasound.evaluation import check_calibration
from ultrasound.phantom import synthetic_sweep


class CalibrationAndEvaluationTests(FileTestCase):
    def test_combined_calibration_matches_two_stage_noncommuting_chain(self):
        pose = np.eye(4)
        pose[:3, 3] = [3, 3, 3]
        a = pose.copy()
        a[:3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
        b = np.eye(4)
        b[:3, 3] = [-2., 4., 1.]
        poses = pose[None]
        separate = calibrated_poses(poses, dict(source='synthetic', T_E_from_P=a, T_P_from_I=b))
        combined = calibrated_poses(poses, dict(source='synthetic', T_E_from_I=a @ b))
        np.testing.assert_allclose(combined, separate)
        with self.assertRaises(ValueError):
            calibrated_poses(poses, dict(source='synthetic', T_E_from_I=a @ b, T_E_from_P=a, T_P_from_I=b))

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
