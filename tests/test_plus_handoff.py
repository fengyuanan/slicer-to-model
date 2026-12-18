import copy
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ultrasound.plus import prepare_segments, write_sequence
from ultrasound.plus_four_sweeps import make_four_sweeps, verify_sequence
from ultrasound.plus_handoff import check_selection, frame_key


def frozen_selection():
    inputs, rows, summaries = [], [], []
    cursor = 0
    for segment in range(4):
        source = dict(source_sha256=str(segment)*64, file=f'source_{segment}.hdf5', sweep_id=2, angle_deg=0)
        inputs.append(source)
        for frame_id in (599, 600, 601):
            reason = 'pose_gap' if segment == 3 and frame_id == 599 else None
            split = 'excluded' if reason else 'holdout' if frame_id == 600 else 'candidate'
            rows.append(dict(**source, frame_id=frame_id, timestamp_s=frame_id*0.1, exclusion_reason=reason,
                             split=split, candidate_order=cursor if split == 'candidate' else None))
            cursor += int(split == 'candidate')
        summaries.append(dict(source_sha256=source['source_sha256'], sweep_id=2, total=3,
                              valid_pose=2 if segment == 3 else 3, holdout_frame_id=600,
                              candidates=1 if segment == 3 else 2))
    return dict(inputs=inputs, frames=rows, sweeps=summaries, total=12, valid_pose=11, holdout=4, candidates=7,
                excluded_by_reason=dict(pose_gap=1))


class SelectionHandoffTests(unittest.TestCase):
    def setUp(self):
        self.manifest = frozen_selection()

    def test_four_sources_keep_same_numbered_frames_and_individual_holdouts(self):
        groups = check_selection(self.manifest)
        self.assertEqual(len(groups), 4)
        self.assertEqual(len({frame_key(r) for r in self.manifest['frames']}), 12)
        self.assertEqual([g[2]['candidates'] for g in groups], [2, 2, 2, 1])

    def test_reject_duplicate_source_key(self):
        self.manifest['frames'].append(copy.deepcopy(self.manifest['frames'][0]))
        with self.assertRaisesRegex(ValueError, '联合标识重复'):
            check_selection(self.manifest)

    def test_reject_holdout_changed_to_candidate(self):
        row = self.manifest['frames'][1]
        row.update(split='candidate', candidate_order=1)
        with self.assertRaisesRegex(ValueError, '泄漏'):
            check_selection(self.manifest)

    def test_reject_invalid_pose_changed_to_candidate(self):
        self.manifest['frames'][9].update(split='candidate', candidate_order=6)
        with self.assertRaisesRegex(ValueError, '泄漏'):
            check_selection(self.manifest)

    def test_reject_stale_totals_or_per_segment_holdout(self):
        self.manifest['total'] = 11
        with self.assertRaisesRegex(ValueError, '全局计数'):
            check_selection(self.manifest)
        self.manifest = frozen_selection()
        self.manifest['sweeps'][2]['holdout_frame_id'] = 599
        with self.assertRaisesRegex(ValueError, '逐段统计'):
            check_selection(self.manifest)

    def test_reject_wrong_candidate_order_or_foreign_file(self):
        self.manifest['frames'][2]['candidate_order'] = 9
        with self.assertRaisesRegex(ValueError, '顺序泄漏'):
            check_selection(self.manifest)
        self.manifest = frozen_selection()
        self.manifest['frames'][0]['file'] = 'foreign.hdf5'
        with self.assertRaisesRegex(ValueError, '输入不符'):
            check_selection(self.manifest)

    def test_reject_nonzero_angle_or_fewer_sources(self):
        self.manifest['inputs'][0]['angle_deg'] = 5
        with self.assertRaisesRegex(ValueError, '0°'):
            check_selection(self.manifest)
        self.manifest['inputs'].pop()
        with self.assertRaisesRegex(ValueError, '四个'):
            check_selection(self.manifest)


class FourSweepGeometryTests(unittest.TestCase):
    def test_source_geometry_pixels_masks_and_serialized_exclusions(self):
        outputs = Path(__file__).resolve().parents[1]/'outputs'
        with TemporaryDirectory(prefix='plus-four-test-', dir=outputs) as temporary:
            out = Path(temporary)
            segments, partitions, _, known_world = make_four_sweeps(out)
            sweep, selected, matrices, index = prepare_segments(segments)
            self.assertEqual([p['candidate_frames'] for p in partitions], [59]*4)
            self.assertEqual(int(selected.sum()), 236)
            np.testing.assert_allclose(matrices[selected], known_world[selected], atol=1e-13, rtol=0)
            self.assertFalse(np.isfinite(matrices[5]).any())
            self.assertFalse(selected[30])
            self.assertFalse(selected[61+30])
            sequence = out/'sequence.mha'
            write_sequence(sequence, sweep, selected, matrices, frame_index=index['frames'])
            result = verify_sequence(sequence, sweep, selected, matrices, index)
            self.assertEqual(result['leaked_holdout_or_invalid_keys'], 0)
            self.assertEqual(result['actual_frames'], 236)
            self.assertEqual(result['excluded_keys'], 8)


if __name__ == '__main__':
    unittest.main()
