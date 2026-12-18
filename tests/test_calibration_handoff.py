from dataclasses import replace
from unittest.mock import patch

import numpy as np

from core.io import digest, read_json, write_json
from tests import FileTestCase
from tests.test_plus_calibration import four_source_case
from ultrasound.geometry import ImageGeometry, calibrated_poses
from ultrasound.openhrf import Sweep
from ultrasound.plus_calibration import checked_sweep, main


class CalibrationHandoffTests(FileTestCase):
    def setUp(self):
        super().setUp()
        from pathlib import Path
        from tempfile import TemporaryDirectory
        out = Path(__file__).resolve().parents[1] / 'outputs'
        out.mkdir(exist_ok=True)
        self.root = Path(self.enterContext(TemporaryDirectory(dir=out)))
        selection, poses, calibration, independent, crossing = four_source_case()
        self.selection = self.root / 'selection.json'
        self.calibration = self.root / 'calibration.json'
        self.check = self.root / 'verified/calibration_check.json'
        write_json(self.selection, selection)
        write_json(self.calibration, calibration)
        write_json(self.root / 'independent.json', independent)
        write_json(self.root / 'pairs.json', crossing)
        cache = self.root / 'source_poses_unverified.npz'
        np.savez(cache, **poses)
        write_json(self.root / 'manifest.json', dict(status='passed', selection=str(self.selection),
                   selection_checksums={str(self.selection): digest(self.selection)}, pose_cache_sha256=digest(cache)))
        src = selection['inputs'][0]
        self.sha = src['source_sha256']
        geom = ImageGeometry(tuple(src['shape_yx']), np.asarray(src['T_I_from_original_pixel']), src['first_valid_row'])
        self.sweep = Sweep(np.array([0]), 0, np.array([2.]), geom, poses['T_unverified_from_E'][:1],
                           np.array(['ok']), None, {})

    def verify(self):
        args = ['plus_calibration', '--inputs', self.root, '--calibration', self.calibration,
                '--independent', self.root / 'independent.json', '--cross-sweep', self.root / 'pairs.json',
                '--out', self.check.parent, '--tolerance-mm', '0.1']
        with patch('sys.argv', list(map(str, args))):
            main()

    def handoff(self, sweep=None):
        return checked_sweep(sweep or self.sweep, self.sha, self.selection, self.calibration, self.check)

    def test_checked_projection_uses_reference_once_and_preserves_crop(self):
        self.verify()
        sweep, chain = self.handoff()
        image = calibrated_poses(sweep.end_poses, chain)[0]
        point = image @ sweep.geometry.cropped_affine @ [3, 1, 0, 1]
        np.testing.assert_allclose(point, [27, 25.5, -13, 1])
        self.assertEqual(chain['verification']['cross_sweep']['point_count'], 4)
        self.assertEqual(chain['verification']['independent']['point_count'], 3)
        with self.assertRaisesRegex(ValueError, '多段标定'):
            calibrated_poses(sweep.end_poses, read_json(self.calibration))

    def test_changed_source_pose_or_calibration_cannot_reuse_check(self):
        self.verify()
        with self.assertRaisesRegex(ValueError, '时间或位姿'):
            self.handoff(replace(self.sweep, times=np.array([3.])))
        self.sha = 'unknown'
        with self.assertRaisesRegex(ValueError, '标定来源'):
            self.handoff()
        self.sha = 'a' * 64
        write_json(self.calibration, dict(read_json(self.calibration), calibration_id='other'))
        with self.assertRaisesRegex(ValueError, 'calibration'):
            self.handoff()

    def test_common_offset_blocks_reconstruction_even_when_pairs_match(self):
        calibration = read_json(self.calibration)
        for binding in calibration['bindings']:
            binding['T_W_from_tracking_reference'][0][3] += 5
        write_json(self.calibration, calibration)
        with self.assertRaises(SystemExit) as fail:
            self.verify()
        self.assertEqual(fail.exception.code, 2)
        result = read_json(self.check)
        self.assertEqual(result['cross_sweep']['max_error_mm'], 0)
        self.assertEqual(result['independent']['max_error_mm'], 5)
        with self.assertRaisesRegex(ValueError, '容差'):
            self.handoff()
