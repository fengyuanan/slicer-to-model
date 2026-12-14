import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import h5py
import numpy as np

from tests import test_optimization as optimization_tests
from ultrasound.training_data import audit_real_selection, audit_synthetic_holdout, inventory_training_data


class TrainingDataTests(unittest.TestCase):
    # 复用优化端的已知几何多段样例，核对同一输入协议。
    save_inputs = optimization_tests.MultiSegmentOptimizationTests.save_inputs

    def setUp(self):
        optimization_tests.MultiSegmentOptimizationTests.setUp(self)
        self.synthetic_path = self.path
        reference = self.root / 'reference.json'
        data = json.loads(reference.read_text(encoding='utf-8'))
        data['source']['synthetic_source'] = 'analytic-training-fixture'
        reference.write_text(json.dumps(data), encoding='utf-8')
        self.manifest['reference_sha256_before'][str(reference)] = hashlib.sha256(reference.read_bytes()).hexdigest()
        # 为优化端的头部样例补入可独立比较的 float32 像素。
        pixel_header = b'ElementType = MET_FLOAT\nCompressedData = False\nBinaryDataByteOrderMSB = False\n'
        sequence_path = self.root / 'sequence.mha'
        sequence_header = sequence_path.read_bytes()
        source_pixels = []
        for segment_id, source in enumerate(self.manifest['plus']['source_segments']):
            path = Path(source['source_file'])
            pixels = np.arange(8, dtype='<f4').reshape(2, 2, 2) + segment_id * 100
            path.write_bytes(pixel_header + path.read_bytes() + pixels.tobytes())
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            sequence_header = sequence_header.replace(source['source_sha256'].encode(), digest.encode())
            source['source_sha256'] = source['input_file_sha256'] = digest
            for row in self.index['frames']:
                if row['segment_index'] == segment_id:
                    row['source_sha256'] = digest
            source_pixels.append(pixels)
        selected_pixels = np.stack([source_pixels[row['segment_index']][row['segment_frame_index']]
                                    for row in self.index['frames'] if row['sequence_index'] is not None])
        sequence_path.write_bytes(pixel_header + sequence_header + selected_pixels.tobytes())
        self.save_inputs()
        self.data_root = self.root / 'raw'
        self.data_root.mkdir()
        frames, inputs, sweeps = [], [], []
        for i in range(2):
            name, digest = f'source_{i}.hdf5', str(i+1)*64
            with h5py.File(self.data_root / name, 'w') as file:
                file['metadata/subject/id'] = 'one_real_phantom'
                file['metadata/subject/type'] = 'phantom'
                file['metadata/credit'] = 'fixture laboratory'
                file['tracks/track_0/data/image/values'] = np.zeros((3, 2, 2), dtype=np.uint8)
                file.attrs['description'] = 'one tracked phantom'
            inputs.append(dict(file=name, source_sha256=digest, sweep_id=2, max_pose_gap_s=0.06))
            sweeps.append(dict(source_sha256=digest, sweep_id=2, total=3, valid_pose=3,
                               holdout_frame_id=530, candidates=2))
            for j in range(3):
                frames.append(dict(source_sha256=digest, sweep_id=2, frame_id=529+j, file=name,
                                   timestamp_s=float(j), split='holdout' if j == 1 else 'candidate',
                                   exclusion_reason=None, candidate_order=None if j == 1 else i*2 + int(j == 2)))
        self.real_manifest = dict(stage='frame_selection', inputs=inputs, sweeps=sweeps, frames=frames,
                                  total=6, candidates=4, holdout=2, valid_pose=6, fused_frames=0,
                                  coordinates=dict(world='unverified', calibration='not_applied'),
                                  excluded_by_reason={}, holdout_policy='within-phantom only')
        self.real_path = self.root / 'real_manifest.json'
        self.save_real()
        sweep = SimpleNamespace(ids=np.array([529, 530, 531]), times=np.arange(3, dtype=float),
                                reasons=np.array(['ok', 'ok', 'ok']), metadata=dict(pose_samples=6, license='CC BY 4.0'))
        mock = patch('ultrasound.training_data.read_sweep', return_value=sweep)
        mock.start()
        self.addCleanup(mock.stop)

    def save_real(self):
        self.real_path.write_text(json.dumps(self.real_manifest), encoding='utf-8')

    def test_groups_same_subject_and_local_numbers_under_joint_keys(self):
        evidence, index = audit_real_selection(self.real_path, self.data_root)
        self.assertEqual(evidence['object_count'], 1)
        self.assertEqual(evidence['source_sweep_count'], 2)
        self.assertEqual(evidence['independent_test_objects'], 0)
        self.assertEqual(evidence['holdout_role'], 'within_object_engineering_check')
        self.assertEqual([row['frame_id'] for row in index['holdout']], [530, 530])
        self.assertNotEqual(index['holdout'][0]['source_sha256'], index['holdout'][1]['source_sha256'])
        self.assertEqual(evidence['license']['status'], 'unknown')
        self.assertEqual(evidence['reference_labels']['status'], 'not_found_in_inspected_HDF5')

    def test_rejects_duplicate_real_compound_identity(self):
        self.real_manifest['frames'][1] = dict(self.real_manifest['frames'][0])
        self.save_real()
        with self.assertRaisesRegex(ValueError, '联合帧标识'):
            audit_real_selection(self.real_path, self.data_root)

    def test_rejects_reclassifying_engineering_holdout_as_input(self):
        self.real_manifest['frames'][1]['split'] = 'candidate'
        self.save_real()
        with self.assertRaisesRegex(ValueError, '划分'):
            audit_real_selection(self.real_path, self.data_root)

    def test_rejects_source_time_and_pose_validity_changes(self):
        self.real_manifest['frames'][0]['timestamp_s'] = 9.
        self.save_real()
        with self.assertRaisesRegex(ValueError, '时间'):
            audit_real_selection(self.real_path, self.data_root)
        self.real_manifest['frames'][0]['timestamp_s'] = 0.
        self.real_manifest['frames'][0]['exclusion_reason'] = 'pose_gap'
        self.save_real()
        with self.assertRaisesRegex(ValueError, '位姿有效性'):
            audit_real_selection(self.real_path, self.data_root)

    def test_rejects_splitting_a_second_subject_into_the_same_object(self):
        with h5py.File(self.data_root / 'source_1.hdf5', 'r+') as file:
            file['metadata/subject/id'][()] = 'second_phantom'
        with self.assertRaisesRegex(ValueError, '对象'):
            audit_real_selection(self.real_path, self.data_root)

    def test_keeps_derived_synthetic_sources_in_one_family_and_audits_holdout(self):
        evidence, index, _ = audit_synthetic_holdout(self.synthetic_path)
        self.assertEqual(evidence['object_count'], 1)
        self.assertEqual(evidence['derived_segments'], 2)
        self.assertEqual(evidence['holdout_parent_frame_ids'], [1])
        self.assertEqual(evidence['heldout_keys_in_sequence'], 0)
        self.assertEqual(evidence['selected_frames_pixels_checked'], 3)
        self.assertFalse(index['holdout'][0]['present_in_input_sequence'])
        self.assertEqual({row['object_id'] for row in index['input'] + index['holdout']}, {'analytic-training-fixture'})
        self.assertEqual(evidence['independent_test_objects'], 0)

    def test_rejects_heldout_identity_entering_fused_sequence(self):
        sequence = self.root / 'sequence.mha'
        sequence.write_bytes(sequence.read_bytes().replace(b'Seq_Frame0000_SourceFrameId = 0',
                                                            b'Seq_Frame0000_SourceFrameId = 1'))
        with self.assertRaisesRegex(ValueError, '融合序列'):
            audit_synthetic_holdout(self.synthetic_path)

    def test_rejects_heldout_pixels_even_when_input_metadata_is_unchanged(self):
        sequence = self.root / 'sequence.mha'
        marker = b'ElementDataFile = LOCAL'
        header, payload = sequence.read_bytes().split(marker, 1)
        ending, pixels = payload.split(b'\n', 1)
        source = (self.root / 'source_0.mha').read_bytes().split(marker, 1)[1].split(b'\n', 1)[1]
        sequence.write_bytes(header + marker + ending + b'\n' + source[16:32] + pixels[16:])
        with self.assertRaisesRegex(ValueError, '实际像素'):
            audit_synthetic_holdout(self.synthetic_path)

    def test_inventory_writes_reusable_hashed_indices_and_honest_readiness(self):
        before = self.real_path.read_bytes()
        out = self.root / 'inventory'
        report_path = inventory_training_data(self.real_path, self.synthetic_path, self.data_root, out)
        report = json.loads(report_path.read_text(encoding='utf-8'))
        self.assertEqual(report['status'], 'passed')
        self.assertFalse(report['readiness']['real_reconstruction_training'])
        self.assertFalse(report['readiness']['independent_real_object_test'])
        self.assertFalse(report['readiness']['training_executed'])
        self.assertTrue(report['readiness']['synthetic_index_and_loader_checks'])
        self.assertEqual(report['grouping']['derived_segments_add_objects'], 0)
        self.assertFalse(report['raw_source_hashes_recomputed'])
        self.assertTrue(report['evidence_files_sha256_unchanged'])
        self.assertEqual(self.real_path.read_bytes(), before)
        for record in list(report['artifacts'].values()) + list(report['inputs'].values()):
            self.assertEqual(hashlib.sha256((out / record['path']).read_bytes()).hexdigest(), record['sha256'])
        index = json.loads((out / report['artifacts']['real_holdout']['path']).read_text(encoding='utf-8'))
        self.assertEqual(len(index['frames']), 2)
        self.assertEqual(index['identity_fields'], ['source_sha256', 'sweep_id', 'frame_id'])
        with self.assertRaises(FileExistsError):
            inventory_training_data(self.real_path, self.synthetic_path, self.data_root, out)

    def test_segmentation_weight_is_hashed_without_loading_or_assigning_reconstruction_role(self):
        weight = self.root / 'weights.bin'
        weight.write_bytes(b'fixture checkpoint, must never be deserialized')
        prediction = self.root / 'prediction.json'
        metadata = dict(weights_sha256=hashlib.sha256(weight.read_bytes()).hexdigest(), label='nodule',
                        training_set='TN3K', weights_license='declared fixture license', validation_status='unreviewed_model_prediction')
        prediction.write_text(json.dumps(metadata), encoding='utf-8')
        path = inventory_training_data(self.real_path, self.synthetic_path, self.data_root, self.root / 'with_weights',
                                       segmentation_weights=weight, prediction_manifest=prediction)
        weights = json.loads(path.read_text(encoding='utf-8'))['weights']
        self.assertFalse(weights['segmentation']['loaded'])
        self.assertFalse(weights['segmentation']['reconstruction_use_validated'])
        self.assertEqual(weights['reconstruction']['status'], 'not_supplied')
        weight.write_bytes(b'changed checkpoint')
        with self.assertRaisesRegex(ValueError, '权重.*哈希'):
            inventory_training_data(self.real_path, self.synthetic_path, self.data_root, self.root / 'bad_weights',
                                    segmentation_weights=weight, prediction_manifest=prediction)
