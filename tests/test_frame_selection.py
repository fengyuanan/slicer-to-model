import h5py
import numpy as np

from core.io import digest, read_json
from tests import FileTestCase
from ultrasound.openhrf import IMAGE, POSE, SCAN, read_sweep
from ultrasound.selection import frozen_split, select_frames


def write_scan(path, intensity, count=5, first=0, source_sha=None):
    with h5py.File(path, 'w') as file:
        if source_sha:
            file.attrs.update(source_sha256=source_sha, source_first_frame=first,
                              frame_time_origin_s=float(first), source_frames=5)
        file['custom/sweep_index'] = np.full(count, 2)
        file[IMAGE + 'values'] = np.full((count, 2, 2), intensity, dtype=np.uint8)
        file[IMAGE + 'coordinates'] = np.array([[[0, 0, 0], [1, 0, 0]],
                                                [[0, 0, 1], [1, 0, 1]]]) * .001
        file[SCAN + 'time_to_next_transmit'] = np.ones((count, 1))
        file[SCAN + 'initial_times'] = [0.]
        file[SCAN + 'sound_speed'] = 1540.
        file[POSE + 'timestamps'] = np.arange(4.)
        file[POSE + 'start_time_offset'] = 0.
        file[POSE + 'rotation_representation'] = 'quaternion_xyzw'
        file[POSE + 'translation'] = np.zeros((4, 3))
        file[POSE + 'rotation'] = np.tile([0., 0., 0., 1.], (4, 1))


class FrameSelectionTests(FileTestCase):
    def test_subset_cannot_reintroduce_holdout_or_collapse_another_source(self):
        left, subset, right = (self.root / name for name in ('left.h5', 'subset.h5', 'right.h5'))
        write_scan(left, 30)
        write_scan(subset, 30, count=3, first=1, source_sha=digest(left))
        write_scan(right, 80)
        out = self.root / 'selection'
        select_frames([(left, 2, 0), (subset, 2, 0), (right, 2, 0)], out)
        result = read_json(out / 'manifest.json')
        self.assertEqual(result['duplicates_removed'], 3)
        self.assertEqual((result['total'], result['valid_pose'], result['candidates']), (10, 8, 6))
        self.assertEqual(result['excluded_by_reason'], {'outside_pose_range': 2})
        rows = result['frames']
        self.assertEqual([(r['file'], r['frame_id']) for r in rows if r['split'] == 'holdout'],
                         [('left.h5', 1), ('right.h5', 1)])
        self.assertEqual([r['candidate_order'] for r in rows], [0, None, 1, 2, None, 3, None, 4, 5, None])
        with h5py.File(subset, 'r') as file:
            sweep = read_sweep(file, 2, 0, None)
            selected, held = frozen_split(result, sweep, digest(subset))
            self.assertEqual(sweep.ids[held].tolist(), [1])
            self.assertEqual(sweep.ids[selected].tolist(), [2, 3])
            sweep.metadata['source_sha256'] = 'unknown'
            with self.assertRaisesRegex(ValueError, '源扫查'):
                frozen_split(result, sweep, digest(subset))
