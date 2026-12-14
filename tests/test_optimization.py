import unittest
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import tempfile
from unittest.mock import patch

import numpy as np
import SimpleITK as sitk

from ultrasound.optimization import (PlusBaseline, image_grid, load_plus_run, optimize,
                                     file_record, verify_plus_passthrough)


class OptimizationTests(unittest.TestCase):
    def setUp(self):
        grayscale = sitk.GetImageFromArray(np.array([[[0, 4], [5, 6]], [[7, 0], [9, 10]]], dtype=np.float32))
        grayscale.SetOrigin((12., -3., 0.25))
        grayscale.SetSpacing((0.3, 0.6, 1.2))
        grayscale.SetDirection((0., -1., 0., 1., 0., 0., 0., 0., 1.))

        support = sitk.Image(grayscale.GetSize(), sitk.sitkUInt8)
        support.CopyInformation(grayscale)
        support[0, 0, 0] = support[1, 0, 0] = 1
        direct = sitk.Image(support)
        direct[1, 0, 0] = 0
        valid = sitk.Image(direct)
        valid[0, 1, 0] = 1
        self.baseline = PlusBaseline(grayscale, support, 'phantom_W', direct_samples=direct, valid_region=valid)

    def test_passthrough_preserves_images_and_grid_for_each_skip_reason(self):
        fields = ('grayscale', 'interpolation_support', 'direct_samples', 'valid_region')
        original = {name: sitk.GetArrayFromImage(getattr(self.baseline, name)) for name in fields}
        cases = (({}, 'disabled'), (dict(enabled=True), 'untrained'),
                 (dict(enabled=True, model_trained=True), 'no_valid_weights'))
        for options, reason in cases:
            with self.subTest(reason=reason):
                result = optimize(self.baseline, **options)
                self.assertEqual(result.skip_reason, reason)
                self.assertEqual(result.enabled, options.get('enabled', False))
                self.assertIs(result.baseline, self.baseline)
                self.assertEqual(result.baseline.coordinate_system, 'phantom_W')
                for name in fields:
                    image = getattr(result.baseline, name)
                    self.assertIs(image, getattr(self.baseline, name))
                    np.testing.assert_array_equal(sitk.GetArrayViewFromImage(image), original[name], strict=True)
                self.assertEqual(result.prediction_mask.GetPixelID(), sitk.sitkUInt8)
                self.assertEqual(result.prediction_mask.GetSize(), (2, 2, 2))
                self.assertEqual(result.prediction_mask.GetOrigin(), (12., -3., 0.25))
                self.assertEqual(result.prediction_mask.GetSpacing(), (0.3, 0.6, 1.2))
                self.assertEqual(result.prediction_mask.GetDirection(), (0., -1., 0., 1., 0., 0., 0., 0., 1.))
                self.assertFalse(sitk.GetArrayViewFromImage(result.prediction_mask).any())

    def test_unknown_observation_stays_unknown_with_positive_support(self):
        baseline = replace(self.baseline, direct_samples=None, valid_region=None)
        result = optimize(baseline)
        self.assertIsNone(result.baseline.direct_samples)
        self.assertIsNone(result.baseline.valid_region)
        self.assertEqual(result.baseline.interpolation_support[1, 0, 0], 1)

    def test_rejects_each_mask_when_its_origin_differs(self):
        misplaced = sitk.Image(self.baseline.interpolation_support)
        misplaced.SetOrigin((0., 0., 0.))
        for field in ('interpolation_support', 'direct_samples', 'valid_region'):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                replace(self.baseline, **{field: misplaced})


class PlusRunOptimizationTests(unittest.TestCase):
    def setUp(self):
        outputs = Path(__file__).resolve().parents[1] / 'outputs'
        outputs.mkdir(exist_ok=True)
        temporary = tempfile.TemporaryDirectory(prefix='optimization-test-', dir=outputs)
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.source = self.root / 'plus'
        self.source.mkdir()
        grayscale = sitk.GetImageFromArray(np.arange(8, dtype=np.float32).reshape(2, 2, 2))
        grayscale.SetOrigin((12., -3., 0.25))
        grayscale.SetSpacing((0.3, 0.6, 1.2))
        grayscale.SetDirection((0., -1., 0., 1., 0., 0., 0., 0., 1.))
        weight = sitk.Image(grayscale.GetSize(), sitk.sitkUInt16)
        weight.CopyInformation(grayscale)
        weight[0, 0, 0] = 2
        weight[1, 0, 0] = 1
        support = sitk.Cast(weight > 0, sitk.sitkUInt8)
        direct = sitk.Image(grayscale.GetSize(), sitk.sitkUInt8)
        direct.CopyInformation(grayscale)
        direct[0, 0, 0] = direct[0, 1, 0] = 1
        files = dict(grayscale='volume.mha', weight='weight.mha',
                     interpolation_support='support.mha', direct_sampling='direct.mha')
        self.images = dict(grayscale=grayscale, weight=weight, interpolation_support=support, direct_sampling=direct)
        for name, image in self.images.items():
            sitk.WriteImage(image, str(self.source / files[name]), True)
        files['sequence'] = 'sequence.mha'
        (self.source / files['sequence']).write_bytes(
            b'DimSize = 2 2 2\nSeq_Frame0000_SourceFrameId = 0\n'
            b'Seq_Frame0001_SourceFrameId = 2\nElementDataFile = LOCAL\n')
        np.savez(self.source / 'transforms.npz', frame_id=np.arange(3), selected=[True, False, True],
                 holdout=[False, True, False], valid_pose=[True, True, True])
        self.manifest = dict(status='passed', run_id='analytic-fixture', source=dict(kind='analytic phantom'),
                             calibration=dict(source='synthetic identity'), source_frames=3,
                             used_frames=[0, 2], holdout_frames=[1], frame_transforms='transforms.npz',
                             plus=dict(version='test', fused_frames=2, sequence_frames=2, files=files,
                                       settings=dict(Interpolation='LINEAR', CompoundingMode='MEAN', FillHoles='OFF'),
                                       grid={**image_grid(grayscale), 'reference_frame': 'Reference (W)',
                                             'units': 'mm', 'array_order': 'zyx'},
                                       observation=dict(interpolation_support='weight > 0',
                                                        direct_sampling='nearest voxel estimate',
                                                        limitation='not exact voxel-center observation',
                                                        interpolation_support_voxels=2,
                                                        direct_sampling_voxels=2, support_only_voxels=1,
                                                        direct_only_voxels=1, unknown_voxels=5)))
        self.path = self.source / 'manifest.json'
        self.write_manifest()

    def write_manifest(self):
        self.path.write_text(json.dumps(self.manifest), encoding='utf-8')

    def test_loads_weight_and_estimate_without_inventing_validity(self):
        run = load_plus_run(self.path)
        self.assertIsNone(run.baseline.valid_region)
        self.assertIsNone(run.baseline.direct_samples)
        self.assertEqual(run.baseline.coordinate_system, 'Reference (W)')
        self.assertEqual(run.baseline.accumulation_weight[0, 0, 0], 2)
        self.assertEqual(run.baseline.direct_sampling_estimate[0, 1, 0], 1)
        self.assertEqual(run.baseline.interpolation_support[0, 1, 0], 0)

    def test_rejects_each_image_with_misaligned_geometry(self):
        geometry = dict(size=(3, 2, 2), origin=(0., 0., 0.), spacing=(1., 1., 1.),
                        direction=(1., 0., 0., 0., 1., 0., 0., 0., 1.))
        for name, original in self.images.items():
            for field, value in geometry.items():
                with self.subTest(image=name, field=field):
                    image = sitk.Image(original)
                    if field == 'size':
                        image = sitk.Image(value, original.GetPixelID())
                        image.SetOrigin(original.GetOrigin())
                        image.SetSpacing(original.GetSpacing())
                        image.SetDirection(original.GetDirection())
                    else:
                        getattr(image, 'Set' + field.capitalize())(value)
                    path = self.source / self.manifest['plus']['files'][name]
                    sitk.WriteImage(image, str(path), True)
                    try:
                        with self.assertRaises(ValueError):
                            load_plus_run(self.path)
                    finally:
                        sitk.WriteImage(original, str(path), True)

    def test_rejects_manifest_grid_mismatch(self):
        for field in ('size_xyz', 'origin_xyz_mm', 'spacing_xyz_mm', 'direction'):
            with self.subTest(field=field):
                original = self.manifest['plus']['grid'][field]
                self.manifest['plus']['grid'][field] = []
                self.write_manifest()
                with self.assertRaisesRegex(ValueError, '网格'):
                    load_plus_run(self.path)
                self.manifest['plus']['grid'][field] = original

    def test_rejects_support_that_disagrees_with_weights(self):
        support = sitk.Image(self.images['interpolation_support'])
        support[1, 0, 0] = 0
        sitk.WriteImage(support, str(self.source / 'support.mha'), True)
        with self.assertRaisesRegex(ValueError, '正 PLUS 累积权重'):
            load_plus_run(self.path)

    def test_rejects_nonbinary_direct_sampling_estimate(self):
        direct = sitk.Image(self.images['direct_sampling'])
        direct[0, 0, 0] = 2
        sitk.WriteImage(direct, str(self.source / 'direct.mha'), True)
        with self.assertRaisesRegex(ValueError, '二值'):
            load_plus_run(self.path)

    def test_rejects_missing_provenance_and_overlapping_split(self):
        self.manifest['source'] = {}
        self.write_manifest()
        with self.assertRaisesRegex(ValueError, '来源'):
            load_plus_run(self.path)
        self.manifest['source'] = dict(kind='analytic phantom')
        self.manifest['holdout_frames'] = [0]
        self.write_manifest()
        with self.assertRaisesRegex(ValueError, '留出帧'):
            load_plus_run(self.path)

    def test_rejects_transform_archive_with_different_frame_order(self):
        np.savez(self.source / 'transforms.npz', frame_id=[2, 1, 0], selected=[True, False, True],
                 holdout=[False, True, False], valid_pose=[True, True, True])
        with self.assertRaisesRegex(ValueError, '帧变换'):
            load_plus_run(self.path)

    def test_accepts_original_file_frame_numbers_above_segment_length(self):
        self.manifest['used_frames'], self.manifest['holdout_frames'] = [529, 531], [530]
        self.write_manifest()
        np.savez(self.source / 'transforms.npz', frame_id=[529, 530, 531], selected=[True, False, True],
                 holdout=[False, True, False], valid_pose=[True, True, True])
        sequence = self.source / 'sequence.mha'
        sequence.write_bytes(sequence.read_bytes().replace(b'SourceFrameId = 0', b'SourceFrameId = 529')
                             .replace(b'SourceFrameId = 2', b'SourceFrameId = 531'))
        run = load_plus_run(self.path)
        self.assertEqual(run.provenance['split']['used_frames'], [529, 531])
        self.assertEqual(run.provenance['split']['holdout_frames'], [530])

    def test_rejects_wrong_archive_length_and_invalid_heldout_pose(self):
        for ids, selected, heldout, valid in (([0, 1], [True, True], [False, False], [True, True]),
                                              ([0, 1, 2], [True, False, True], [False, True, False], [True, False, True])):
            with self.subTest(ids=ids):
                np.savez(self.source / 'transforms.npz', frame_id=ids, selected=selected, holdout=heldout, valid_pose=valid)
                with self.assertRaisesRegex(ValueError, '帧变换'):
                    load_plus_run(self.path)

    def test_rejects_nonmetadata_source(self):
        self.manifest['source'] = 'source name without metadata'
        self.write_manifest()
        with self.assertRaisesRegex(ValueError, '来源'):
            load_plus_run(self.path)

    def test_rejects_sequence_with_a_holdout_frame(self):
        sequence = self.source / 'sequence.mha'
        sequence.write_bytes(sequence.read_bytes().replace(b'SourceFrameId = 2', b'SourceFrameId = 1'))
        with self.assertRaisesRegex(ValueError, '序列源帧'):
            load_plus_run(self.path)

    def test_rejects_incorrect_source_counts_before_creating_output(self):
        self.manifest['plus']['observation']['direct_only_voxels'] = 0
        self.write_manifest()
        with self.assertRaisesRegex(ValueError, '来源计数'):
            verify_plus_passthrough(self.path, self.root / 'result')
        self.assertFalse((self.root / 'result').exists())

    def test_three_skip_cases_have_readable_artifacts_and_unchanged_source(self):
        before = {path.name: path.read_bytes() for path in self.source.iterdir()}
        out = self.root / 'result'
        report_path = verify_plus_passthrough(self.path, out)
        report = json.loads(report_path.read_text(encoding='utf-8'))
        self.assertEqual(report['status'], 'passed')
        self.assertEqual([case['skip_reason'] for case in report['cases']],
                         ['disabled', 'untrained', 'no_valid_weights'])
        self.assertIsNone(report['valid_region'])
        self.assertIsNone(report['confirmed_direct_samples'])
        self.assertEqual(report['measured']['direct_only_voxels'], 1)
        self.assertEqual(report['split'], dict(source_frames=3, used_frames=[0, 2], holdout_frames=[1]))
        self.assertEqual(report['observation'], self.manifest['plus']['observation'])
        self.assertEqual(report['source'], self.manifest['source'])
        for record in report['inputs'].values():
            self.assertFalse(Path(record['path']).is_absolute())
            self.assertEqual(hashlib.sha256((out / record['path']).read_bytes()).hexdigest(), record['sha256'])
        for case in report['cases']:
            prediction_record = case['prediction_mask']
            path = out / prediction_record['path']
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), prediction_record['sha256'])
            prediction = sitk.ReadImage(str(path))
            self.assertEqual(image_grid(prediction), image_grid(self.images['grayscale']))
            self.assertFalse(sitk.GetArrayViewFromImage(prediction).any())
            self.assertTrue(case['voxel_bytes_unchanged'])
            self.assertTrue(case['provenance_unchanged'])
            self.assertFalse(case['weights_loaded'])
        self.assertEqual(before, {path.name: path.read_bytes() for path in self.source.iterdir()})
        with self.assertRaises(FileExistsError):
            verify_plus_passthrough(self.path, out)


class MultiSegmentOptimizationTests(unittest.TestCase):
    def setUp(self):
        outputs = Path(__file__).resolve().parents[1] / 'outputs'
        outputs.mkdir(exist_ok=True)
        temporary = tempfile.TemporaryDirectory(prefix='optimization-multi-test-', dir=outputs)
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.path = self.root / 'manifest.json'
        image = sitk.GetImageFromArray(np.arange(8, dtype=np.float32).reshape(2, 2, 2))
        support = sitk.Cast(image >= 0, sitk.sitkUInt8)
        files = dict(grayscale='gray.mha', weight='weight.mha', interpolation_support='support.mha',
                     direct_sampling='direct.mha', sequence='sequence.mha',
                     sequence_index='index.json', frame_transforms='transforms.npz')
        for name in ('grayscale', 'weight', 'interpolation_support', 'direct_sampling'):
            sitk.WriteImage(image if name == 'grayscale' else support, str(self.root / files[name]), True)
        reference = dict(source=dict(kind='analytic fixture'), calibration=dict(source='known fixture geometry'),
                         source_frames=4, used_frames=[0, 2, 3], holdout_frames=[1])
        ref = self.root / 'reference.json'
        ref.write_text(json.dumps(reference), encoding='utf-8')
        sources, partitions, rows = [], [], []
        sequence = ['DimSize = 2 2 3']
        for segment_id in range(2):
            times = [segment_id * 2., segment_id * 2. + 1.]
            chosen = [True, segment_id == 1]
            source_path = self.root / f'source_{segment_id}.mha'
            source_header = ['DimSize = 2 2 2']
            for j in range(2):
                prefix = f'Seq_Frame{j:04d}_'
                source_header.extend([prefix+f'SourceFrameId = {j}', prefix+f'Timestamp = {times[j]}',
                                      prefix+'ImageStatus = OK', prefix+'ImageToReferenceTransformStatus = OK',
                                      prefix+'ImageToReferenceTransform = 1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1'])
            source_path.write_text('\n'.join(source_header+['ElementDataFile = LOCAL', '']), encoding='ascii')
            digest = hashlib.sha256(source_path.read_bytes()).hexdigest()
            source = dict(segment_index=segment_id, source_file=str(source_path), source_sha256=digest,
                          input_file_sha256=digest, sweep_id=0, source_frames=2, selected_frames=sum(chosen),
                          T_W_from_reference=np.eye(4).tolist())
            sources.append(source)
            partitions.append(dict(segment_index=segment_id, file=source_path.name, local_frame_ids=[0, 1],
                                   parent_frame_ids=[segment_id*2, segment_id*2+1], source_times_s=times,
                                   heldout_local_ids=[] if segment_id else [1]))
            for j in range(2):
                seq = sum(row['sequence_index'] is not None for row in rows) if chosen[j] else None
                row = dict(source_file=str(source_path), source_sha256=digest, sweep_id=0, frame_id=j,
                           timestamp_s=times[j], segment_index=segment_id, segment_frame_index=j,
                           sequence_index=seq, exclusion_reason=None if chosen[j] else 'not_selected')
                rows.append(row)
                if chosen[j]:
                    prefix = f'Seq_Frame{seq:04d}_'
                    sequence.extend([prefix+f'SourceFrameId = {j}', prefix+'SourceSha256 = '+digest,
                                     prefix+'SourceSweepId = 0', prefix+f'SourceSegmentIndex = {segment_id}',
                                     prefix+f'Timestamp = {times[j]}', prefix+'ImageStatus = OK',
                                     prefix+'ImageToReferenceTransformStatus = OK',
                                     prefix+'ImageToReferenceTransform = 1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1'])
        (self.root / 'sequence.mha').write_text('\n'.join(sequence+['ElementDataFile = LOCAL', '']), encoding='ascii')
        self.index = dict(identity_fields=['source_sha256', 'sweep_id', 'frame_id'], sources=sources, frames=rows)
        self.arrays = dict(frame_id=np.array([0, 1, 0, 1]), frame_time_s=np.arange(4, dtype=float),
                           selected=np.array([True, False, True, True]), segment_index=np.array([0, 0, 1, 1]),
                           T_W_from_cropped_pixel=np.repeat(np.eye(4)[None], 4, axis=0))
        self.manifest = dict(status='passed', run_id='multi-fixture', geometry_source='known synthetic geometry',
                             reference_manifest=str(ref), reference_sha256_before={str(ref): hashlib.sha256(ref.read_bytes()).hexdigest()},
                             source_partitions=partitions,
                             plus=dict(version='test', fused_frames=3, sequence_frames=3, files=files,
                                       source_segments=sources, settings=dict(Interpolation='LINEAR'),
                                       grid={**image_grid(image), 'reference_frame': 'Reference (W)',
                                             'units': 'mm', 'array_order': 'zyx'},
                                       observation=dict(interpolation_support='positive weight',
                                                        direct_sampling='pixel center estimate', limitation='unknown validity')))
        self.save_inputs()

    def save_inputs(self):
        self.path.write_text(json.dumps(self.manifest), encoding='utf-8')
        (self.root / 'index.json').write_text(json.dumps(self.index), encoding='utf-8')
        np.savez(self.root / 'transforms.npz', **self.arrays)

    def test_accepts_local_duplicates_and_preserves_multi_provenance(self):
        run = load_plus_run(self.path)
        self.assertEqual(run.provenance['sequence_validation']['unique_source_keys'], 4)
        self.assertEqual(run.provenance['sequence_validation']['repeated_local_frame_ids'], 2)
        self.assertEqual(run.provenance['split']['holdout_parent_frame_ids'], [1])
        self.assertEqual(run.provenance['sequence_index'], self.index)
        self.assertEqual(run.provenance['source_segments'], self.manifest['plus']['source_segments'])
        self.assertIsNone(run.baseline.valid_region)
        self.assertNotIn('source', run.manifest)

    def test_rejects_duplicate_compound_identity(self):
        self.index['frames'][2]['source_sha256'] = self.index['frames'][0]['source_sha256']
        self.save_inputs()
        with self.assertRaisesRegex(ValueError, '联合帧标识'):
            load_plus_run(self.path)

    def test_rejects_changed_actual_selection_and_nonboolean_masks(self):
        for selected in (np.array([True, True, False, True]), np.array([1, 0, 1, 1])):
            with self.subTest(selected=selected.tolist()):
                self.arrays['selected'] = selected
                self.save_inputs()
                with self.assertRaisesRegex(ValueError, '选择掩码|变换档案'):
                    load_plus_run(self.path)

    def test_rejects_wrong_index_order_and_heldout_sequence_entry(self):
        for position, value in ((2, 0), (1, 1)):
            with self.subTest(position=position):
                old = self.index['frames'][position]['sequence_index']
                self.index['frames'][position]['sequence_index'] = value
                self.save_inputs()
                with self.assertRaisesRegex(ValueError, '序列'):
                    load_plus_run(self.path)
                self.index['frames'][position]['sequence_index'] = old

    def test_rejects_changed_archive_time_and_geometry(self):
        for field in ('frame_time_s', 'T_W_from_cropped_pixel'):
            with self.subTest(field=field):
                old = self.arrays[field].copy()
                self.arrays[field].flat[0] += 1
                self.save_inputs()
                with self.assertRaisesRegex(ValueError, '变换档案|已知几何'):
                    load_plus_run(self.path)
                self.arrays[field] = old

    def test_rejects_mha_identity_time_transform_status_and_count_errors(self):
        sequence = self.root / 'sequence.mha'
        original = sequence.read_text(encoding='ascii')
        changes = (('SourceFrameId = 0', 'SourceFrameId = 9'),
                   ('SourceSha256 = ', 'SourceSha256 = forged'),
                   ('SourceSweepId = 0', 'SourceSweepId = 1'),
                   ('SourceSegmentIndex = 0', 'SourceSegmentIndex = 1'),
                   ('Timestamp = 0.0', 'Timestamp = 0.5'),
                   ('ImageToReferenceTransform = 1', 'ImageToReferenceTransform = 2'),
                   ('ImageStatus = OK', 'ImageStatus = INVALID'), ('DimSize = 2 2 3', 'DimSize = 2 2 4'))
        for before, after in changes:
            with self.subTest(before=before):
                sequence.write_text(original.replace(before, after, 1), encoding='ascii')
                with self.assertRaisesRegex(ValueError, '多段'):
                    load_plus_run(self.path)

    def test_rejects_changed_parent_holdout_and_source_file_hash(self):
        self.manifest['source_partitions'][0]['heldout_local_ids'] = [0]
        self.save_inputs()
        with self.assertRaisesRegex(ValueError, '选择掩码'):
            load_plus_run(self.path)
        self.manifest['source_partitions'][0]['heldout_local_ids'] = [1]
        self.manifest['source_partitions'][0]['parent_frame_ids'] = [1, 0]
        self.save_inputs()
        with self.assertRaisesRegex(ValueError, '父帧划分'):
            load_plus_run(self.path)
        self.manifest['source_partitions'][0]['parent_frame_ids'] = [0, 1]
        self.save_inputs()
        (self.root / 'source_0.mha').write_bytes(b'changed source')
        with self.assertRaisesRegex(ValueError, '哈希'):
            load_plus_run(self.path)

    def test_keeps_joint_keys_and_geometry_basis_in_three_state_report(self):
        report_path = verify_plus_passthrough(self.path, self.root / 'result')
        report = json.loads(report_path.read_text(encoding='utf-8'))
        self.assertEqual(report['geometry_source'], self.manifest['geometry_source'])
        self.assertEqual(report['sequence_index'], self.index)
        self.assertEqual(report['split']['holdout_frames'][0]['frame_id'], 1)
        self.assertEqual(report['reference_provenance']['calibration']['source'], 'known fixture geometry')
        self.assertEqual([case['skip_reason'] for case in report['cases']],
                         ['disabled', 'untrained', 'no_valid_weights'])
        self.assertTrue(report['source_files_unchanged'])
        self.assertNotIn('source', report)
        for record in report['inputs'].values():
            self.assertEqual(hashlib.sha256((report_path.parent / record['path']).read_bytes()).hexdigest(), record['sha256'])

    def test_cross_drive_records_use_resolvable_absolute_paths(self):
        with patch('ultrasound.optimization.os.path.relpath', side_effect=ValueError('different drives')):
            record = file_record(self.path, self.root / 'result')
        self.assertEqual(Path(record['path']), self.path.resolve())
        self.assertEqual(record['sha256'], hashlib.sha256(self.path.read_bytes()).hexdigest())
