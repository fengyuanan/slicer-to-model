import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from core.io import write_json
from ultrasound.geometry import ImageGeometry
from ultrasound.openhrf import Sweep
from ultrasound.plus import PlusSegment, prepare_segments, write_sequence
from ultrasound.plus_multisegment_regression import read_sequence


class PlusSegmentTests(unittest.TestCase):
    def setUp(self):
        outputs = Path(__file__).resolve().parents[1]/'outputs'
        outputs.mkdir(exist_ok=True)
        self.root = Path(self.enterContext(TemporaryDirectory(prefix='plus-segment-tests-', dir=outputs)))

    def segment(self, name, *, first_row=0, times=(0., 0.1), metadata=None):
        source = self.root/name
        source.write_bytes(name.encode('ascii'))
        images = np.arange(12).reshape(2, 3, 2).astype(np.float32)

        def batches():
            yield 0, images

        matrices = np.repeat(np.eye(4)[None], 2, axis=0)
        sweep = Sweep(np.array([0, 1]), 0, np.array(times), ImageGeometry((3, 2), np.eye(4), first_row),
                      matrices, np.array(['ok', 'ok']), batches, metadata or {})
        return PlusSegment(source, sweep, np.ones(2, dtype=bool), matrices, np.eye(4))

    def test_joint_identity_order_original_clocks_transform_and_pixels(self):
        first = self.segment('first', times=(10., 10.1))
        second = self.segment('second')
        second.T_W_from_reference = np.array([[0., -1, 0, 2], [1, 0, 0, 3], [0, 0, 1, 4], [0, 0, 0, 1]])
        first.selected[1] = False
        sweep, selected, matrices, index = prepare_segments([first, second])
        np.testing.assert_array_equal(sweep.ids, [0, 1, 0, 1])
        np.testing.assert_array_equal(sweep.times, [10, 10.1, 0, 0.1])
        np.testing.assert_array_equal(matrices[2] @ [1, 2, 3, 1], [0, 4, 7, 1])
        self.assertEqual([row['sequence_index'] for row in index['frames']], [0, None, 1, 2])
        self.assertNotEqual(index['frames'][0]['source_sha256'], index['frames'][2]['source_sha256'])
        sequence = self.root/'sequence.mha'
        write_sequence(sequence, sweep, selected, matrices, frame_index=index['frames'])
        header, pixels = read_sequence(sequence)
        self.assertEqual(header['Seq_Frame0001_SourceFrameId'], '0')
        self.assertEqual(header['Seq_Frame0001_Timestamp'], '0.000000000000')
        self.assertEqual(header['Seq_Frame0001_SourceSegmentIndex'], '1')
        np.testing.assert_array_equal(pixels[:, 0, 0], [0, 0, 6])

    def test_reject_duplicate_original_source_keys_across_subset_files(self):
        metadata = dict(source_sha256='a'*64)
        first = self.segment('subset1', metadata=metadata)
        second = self.segment('subset2', metadata=metadata)
        with self.assertRaisesRegex(ValueError, '联合标识重复'):
            prepare_segments([first, second])

    def test_same_source_different_sweeps_keeps_both(self):
        first = self.segment('source')
        second = replace(first, sweep=replace(first.sweep, sweep_id=1))
        _, selected, _, index = prepare_segments([first, second])
        self.assertEqual(int(selected.sum()), 4)
        self.assertEqual([row['sweep_id'] for row in index['frames']], [0, 0, 1, 1])

    def test_reject_scaled_reflected_or_nonfinite_reference_transform(self):
        segment = self.segment('source')
        for value in (2., -1., np.nan):
            with self.subTest(value=value):
                segment.T_W_from_reference[0, 0] = value
                with self.assertRaisesRegex(ValueError, '刚体变换'):
                    prepare_segments([segment])

    def test_crops_each_source_before_concatenating(self):
        first = self.segment('first', first_row=1)
        second = self.segment('second')
        second.sweep.geometry = replace(second.sweep.geometry, shape=(2, 2))

        def batches():
            yield 0, np.full((2, 2, 2), 20., dtype=np.float32)

        second.sweep.batches = batches
        sweep, selected, matrices, _ = prepare_segments([first, second])
        path = self.root/'cropped.mha'
        write_sequence(path, sweep, selected, matrices)
        _, pixels = read_sequence(path)
        self.assertEqual(pixels.shape, (4, 2, 2))
        np.testing.assert_array_equal(pixels[:, 0, 0], [2, 8, 20, 20])

    def test_reject_mismatched_shapes_or_selected_invalid_pose(self):
        first = self.segment('first')
        second = self.segment('second', first_row=1)
        with self.assertRaisesRegex(ValueError, '尺寸必须一致'):
            prepare_segments([first, second])
        first.sweep.reasons[0] = 'no'
        with self.assertRaisesRegex(ValueError, '有效时间和像素变换'):
            prepare_segments([first])
        first.selected[0] = False
        _, selected, _, index = prepare_segments([first])
        self.assertEqual(int(selected.sum()), 1)
        self.assertEqual(index['frames'][0]['exclusion_reason'], 'no')

    def test_reject_empty_selection(self):
        with self.assertRaisesRegex(ValueError, '不能为空'):
            prepare_segments([])
        segment = self.segment('source')
        segment.selected[:] = False
        with self.assertRaisesRegex(ValueError, '没有选中帧'):
            prepare_segments([segment])

    def test_unselected_invalid_time_and_pose_remain_excluded_and_serializable(self):
        segment = self.segment('source')
        segment.selected[0] = False
        segment.sweep.times[0] = np.nan
        segment.matrices[0] = np.nan
        segment.sweep.reasons = np.array(['invalid_frame_time', 'ok'])
        _, selected, _, index = prepare_segments([segment])
        write_json(self.root/'index.json', index)
        self.assertEqual(int(selected.sum()), 1)
        self.assertIsNone(index['frames'][0]['timestamp_s'])
        self.assertIsNone(index['frames'][0]['sequence_index'])
        self.assertEqual(index['frames'][0]['exclusion_reason'], 'invalid_frame_time')


if __name__ == '__main__':
    unittest.main()
