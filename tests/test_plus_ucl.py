import io
import unittest
import zipfile

import numpy as np

from ultrasound.plus_ucl import grid_planes, scans_for_subject, sector_mask, select_frames


class UclTests(unittest.TestCase):
    def test_delayed_status_and_end_of_sequence(self):
        fields = {}
        for i in range(10):
            tag = f'Seq_Frame{i:04d}_'
            pose = np.eye(4)
            pose[0, 3] = 10*i
            fields[tag+'ProbeToTrackerTransform'] = ' '.join(map(str, pose.ravel()))
            fields[tag+'Timestamp'] = str(i*.05)
            fields[tag+'ImageStatus'] = 'INVALID' if i == 4 else 'OK'
            fields[tag+'ProbeToTrackerTransformStatus'] = 'MISSING' if i == 6 else 'OK'
        # Image 2 has a good same-index pose but its delayed pose 6 is missing.
        ids, poses, times, delta, excluded = select_frames(fields, 10, 1, 7)
        self.assertEqual(ids, [1, 3, 5])
        self.assertEqual(set(excluded), {2, 4, 6})
        np.testing.assert_allclose(poses[:, 0, 3], [50, 70, 90])
        np.testing.assert_allclose(times, [.05, .15, .25])
        np.testing.assert_allclose(delta, .2)
        self.assertEqual(select_frames(fields, 10, 1, 3)[0], [1])

    def test_association_uses_side_orientation_and_trajectory(self):
        rows = ('scan_name,start,end\nRH_Ver_C_20220101_010000.mha,2,8\n'
                'LH_Par_L_20220101_010500.mha,18,39\nLH_Ver_L_20220101_010200.mha,6,27\n')
        with zipfile.ZipFile(io.BytesIO(), 'w') as archive:
            archive.writestr('Freehand_US_data/007/valid_frames.csv', rows)
            scans = scans_for_subject(archive, '007')
        self.assertEqual(scans['LH', 'Ver', 'L'], ('Freehand_US_data/007/LH_Ver_L_20220101_010200.mha', 6, 27))
        self.assertEqual(scans['LH', 'Par', 'L'][1:], (18, 39))
        self.assertNotIn(('RH', 'Ver', 'L'), scans)

    def test_sector_retains_dark_samples_and_excludes_fixed_icon(self):
        frames = np.zeros((3, 7, 9), np.uint8)
        frames[1, 2:6, 2:7] = 15
        frames[:, 4, 4] = 170
        frames[1, 0, 0] = 80
        mask = sector_mask(frames)
        self.assertEqual(mask.sum(), 19)
        self.assertTrue(mask[2, 3])
        self.assertEqual(frames[0, 2, 3], 0)
        self.assertFalse(mask[4, 4])
        self.assertFalse(mask[0, 0])

    def test_common_bounds_include_negative_axes_and_translation(self):
        ver = np.diag([.2, .25, 1., 1.])
        par = np.array([[0, 0, 1, -19.4], [0, .25, 0, -27], [-.2, 0, 0, -730.3], [0, 0, 0, 1.]])
        planes, lo, size = grid_planes(ver[None], par[None])
        np.testing.assert_equal(lo, [-21, -28, -860])
        hi = lo + size - 1
        np.testing.assert_equal(hi, [129, 121, 1])
        np.testing.assert_allclose(planes[0] @ [0, 0, 0, 1], [*lo, 1])
        np.testing.assert_allclose(planes[1] @ [639, 479, 0, 1], [*hi, 1])
