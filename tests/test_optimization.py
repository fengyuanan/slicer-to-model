import unittest
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
import SimpleITK as sitk

from ultrasound.optimization import (PlusBaseline, image_grid, load_plus_run, optimize,
                                     verify_plus_passthrough)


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
