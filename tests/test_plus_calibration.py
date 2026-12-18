import copy
import unittest

import numpy as np

from ultrasound.plus_calibration import evaluate_calibration


def synthetic_case():
    image = [[.5, 0, 0, -1], [0, 0, -1, 0], [0, 2, 0, -2], [0, 0, 0, 1]]
    pose = np.array([[0., -1, 0, 10], [1, 0, 0, 20], [0, 0, 1, 30], [0, 0, 0, 1]])
    world = np.array([[0., 0, 1, -4], [0, 1, 0, 2], [-1, 0, 0, 1], [0, 0, 0, 1]])
    second = np.eye(4)
    second[0, 3] = 5
    inputs = [dict(source_sha256=letter*64, file=name, sweep_id=0, shape_yx=[8, 7], first_valid_row=1,
                   T_I_from_original_pixel=image) for letter, name in (('a', 'transverse_synthetic.hdf5'), ('b', 'longitudinal_synthetic.hdf5'))]
    frames = [dict(source_sha256=s['source_sha256'], sweep_id=0, frame_id=0, timestamp_s=2., exclusion_reason=None) for s in inputs]
    selection = dict(kind='known synthetic geometry, not real calibration', inputs=inputs, frames=frames)
    poses = dict(source_sha256=np.array([r['source_sha256'] for r in inputs]), sweep_id=np.array([0, 0]),
        frame_id=np.array([0, 0]), frame_time_s=np.array([2., 2.]), valid_pose=np.array([True, True]),
        T_unverified_from_E=np.stack([pose, np.linalg.inv(second) @ world @ pose]))
    calibration = dict(calibration_id='synthetic-calibration', source='known analytic construction', units='mm',
        world_frame='synthetic-W', pose_frame='end_effector', pixel_coordinates='original_zero_based_uv',
        T_E_from_I=[[1, 0, 0, 3], [0, 0, -1, -2], [0, 1, 0, 1], [0, 0, 0, 1]],
        fit_records_source='analytic transform, no fitted observations', fit_observations=[],
        bindings=[dict(source_sha256=s['source_sha256'], sweep_id=0, tracking_reference_id=f'R{i}',
                       mounting_id='analytic-mount', source='analytic reference change', T_W_from_tracking_reference=m.tolist())
                  for i, (s, m) in enumerate(zip(inputs, (world, second)))])
    observations, pairs = [], []
    # 独立手算参考，包含非交换旋转、平移和原图非等距像素尺度。
    for i, (uv, target) in enumerate((([3, 2], [27, 25.5, -13]), ([2, 3], [27, 25, -15]), ([5, 4], [27, 26.5, -17]))):
        a = dict(observation_id=f'validation-a-{i}', landmark_id=f'landmark-{i}', role='validation',
                 source_sha256=inputs[0]['source_sha256'], sweep_id=0, frame_id=0, timestamp_s=2., pixel_uv=uv)
        b = dict(a, observation_id=f'validation-b-{i}', source_sha256=inputs[1]['source_sha256'])
        observations.append(dict(a, world_xyz_mm=target, reference_source='independent analytic hand calculation',
                                 reference_acquisition_id='synthetic-independent-points'))
        pairs.append(dict(landmark_id=a['landmark_id'], role='validation', a=a, b=b))
    independent = dict(source='synthetic independent coordinates', world_frame='synthetic-W', units='mm',
                       pixel_coordinates='original_zero_based_uv', calibration_id=calibration['calibration_id'], points=observations)
    crossing = dict(source='synthetic known landmark pairs', world_frame='synthetic-W', units='mm',
                    pixel_coordinates='original_zero_based_uv', calibration_id=calibration['calibration_id'], pairs=pairs)
    return selection, poses, calibration, independent, crossing


def four_source_case():
    """Four synthetic streams with repeated frame numbers and independent reference frames."""
    selection, poses, calibration, independent, crossing = synthetic_case()
    for i in range(2):
        source = selection['inputs'][i]
        sha = 'cd'[i] * 64
        name = source['file'].replace('synthetic', 'synthetic_2')
        selection['inputs'].append(dict(source, source_sha256=sha, file=name))
        selection['frames'].append(dict(selection['frames'][i], source_sha256=sha))
        binding = copy.deepcopy(calibration['bindings'][i])
        binding.update(source_sha256=sha, tracking_reference_id=f'R{i+2}')
        calibration['bindings'].append(binding)
    poses = {k: np.concatenate((v, v)) for k, v in poses.items()}
    poses['source_sha256'][2:] = ['c'*64, 'd'*64]
    # 改变两路的跟踪原点，点在 W 中的位置保持不变。
    for i in (2, 3):
        transform = np.array(calibration['bindings'][i]['T_W_from_tracking_reference'])
        delta = np.array([8, -2, 3]) * i
        poses['T_unverified_from_E'][i, :3, 3] -= delta
        transform[:3, 3] += transform[:3, :3] @ delta
        calibration['bindings'][i]['T_W_from_tracking_reference'] = transform.tolist()
    pairs = []
    for a, b, point in ((0, 1, 0), (0, 3, 1), (2, 1, 1), (2, 3, 2)):
        pair = copy.deepcopy(crossing['pairs'][point])
        for side, i in [('a', a), ('b', b)]:
            pair[side].update(source_sha256=selection['inputs'][i]['source_sha256'],
                              observation_id=f'synthetic-{i}-{point}')
        pairs.append(pair)
    crossing['pairs'] = pairs
    return selection, poses, calibration, independent, crossing


class PlusCalibrationTests(unittest.TestCase):
    def setUp(self):
        self.selection, self.poses, self.calibration, self.independent, self.crossing = synthetic_case()

    def evaluate(self, **options):
        return evaluate_calibration(self.selection, self.poses, self.calibration, self.independent, self.crossing, **options)

    def test_known_noncommuting_geometry_reports_exact_independent_and_cross_errors(self):
        report = self.evaluate()
        self.assertEqual(report['independent']['point_count'], 3)
        self.assertEqual(report['cross_sweep']['point_count'], 3)
        self.assertLess(report['independent']['max_error_mm'], 1e-12)
        self.assertLess(report['cross_sweep']['rms_error_mm'], 1e-12)
        self.assertEqual(report['acceptance'], 'not_assessed_no_tolerance')

    def test_known_geometry_with_explicit_tolerance(self):
        self.assertEqual(self.evaluate(tolerance_mm=1e-6)['acceptance'], 'within_supplied_tolerance')

    def test_existing_two_stage_chain_and_duplicate_application_rejection(self):
        self.calibration['T_P_from_I'] = self.calibration.pop('T_E_from_I')
        self.calibration['T_E_from_P'] = np.eye(4).tolist()
        self.assertEqual(self.evaluate()['independent']['max_error_mm'], 0)
        self.calibration['T_E_from_I'] = None
        self.assertEqual(self.evaluate()['independent']['max_error_mm'], 0)
        self.calibration['T_E_from_I'] = np.eye(4).tolist()
        with self.assertRaisesRegex(ValueError, '避免重复应用'):
            self.evaluate()

    def test_one_source_five_mm_misalignment_is_measured_and_fails_supplied_tolerance(self):
        self.calibration['bindings'][1]['T_W_from_tracking_reference'][0][3] += 5
        report = self.evaluate(tolerance_mm=1e-6)
        self.assertEqual(report['cross_sweep']['rms_error_mm'], 5)
        self.assertEqual(report['cross_sweep']['max_error_mm'], 5)
        self.assertEqual(report['independent']['max_error_mm'], 0)
        self.assertEqual(report['acceptance'], 'outside_supplied_tolerance')

    def test_common_extrinsic_error_needs_independent_world_points(self):
        self.calibration['T_E_from_I'][0][3] += 5
        report = self.evaluate(tolerance_mm=1e-6)
        self.assertAlmostEqual(report['independent']['rms_error_mm'], 5)
        self.assertAlmostEqual(report['cross_sweep']['rms_error_mm'], 0)
        self.assertEqual(report['acceptance'], 'outside_supplied_tolerance')

    def test_wrong_source_or_calibration_binding_rejected(self):
        self.independent['points'][0]['source_sha256'] = 'f'*64
        with self.assertRaisesRegex(ValueError, '来源未匹配'):
            self.evaluate()
        self.independent = synthetic_case()[3]
        self.calibration['bindings'][0]['source_sha256'] = 'f'*64
        with self.assertRaisesRegex(ValueError, '适用来源'):
            self.evaluate()

    def test_fitted_observation_id_or_renamed_same_pixel_rejected(self):
        fitted = copy.deepcopy(self.independent['points'][0])
        self.calibration['fit_observations'] = [fitted]
        with self.assertRaisesRegex(ValueError, '拟合与验证'):
            self.evaluate()
        self.calibration['fit_observations'][0]['observation_id'] = 'renamed-fit-point'
        with self.assertRaisesRegex(ValueError, '拟合与验证'):
            self.evaluate()

    def test_role_fit_rejected(self):
        self.crossing['pairs'][0]['a']['role'] = 'fit'
        with self.assertRaisesRegex(ValueError, '拟合与验证'):
            self.evaluate()

    def test_timestamp_pose_validity_and_cropped_pixel_rejected(self):
        self.independent['points'][0]['timestamp_s'] = 2.01
        with self.assertRaisesRegex(ValueError, '时间戳'):
            self.evaluate()
        self.independent = synthetic_case()[3]
        self.poses['valid_pose'][0] = False
        with self.assertRaisesRegex(ValueError, '同步位姿'):
            self.evaluate()
        self.poses['valid_pose'][0] = True
        self.independent['points'][0]['pixel_uv'][1] = 0
        with self.assertRaisesRegex(ValueError, '有效成像区'):
            self.evaluate()

    def test_incorrect_units_pixel_convention_or_world_rejected(self):
        for field, value in (('units', 'm'), ('pixel_coordinates', 'cropped_uv'), ('world_frame', 'another-world')):
            original = self.independent[field]
            self.independent[field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.evaluate()
            self.independent[field] = original

    def test_incorrect_landmark_pair_and_duplicate_observations_rejected(self):
        self.crossing['pairs'][0]['b']['landmark_id'] = 'other-landmark'
        with self.assertRaisesRegex(ValueError, '同一已确认'):
            self.evaluate()
        self.crossing = synthetic_case()[4]
        self.independent['points'].append(copy.deepcopy(self.independent['points'][0]))
        with self.assertRaisesRegex(ValueError, '验证观测重复'):
            self.evaluate()

    def test_missing_transform_stays_blocked_without_assumed_identity(self):
        self.calibration['T_E_from_I'] = None
        report = self.evaluate()
        self.assertEqual(report['status'], 'blocked_missing_information')
        self.assertIsNone(report['independent']['rms_error_mm'])
        self.assertIn('calibration.T_E_from_I', report['missing_fields'])

    def test_pose_cache_source_mismatch_rejected(self):
        self.poses['source_sha256'][0] = 'f'*64
        with self.assertRaisesRegex(ValueError, '位姿缓存'):
            self.evaluate()


    def test_only_first_sweep_bound_and_no_crossing_preserves_independent_errors(self):
        self.calibration['bindings'] = self.calibration['bindings'][:1]
        self.independent['points'][1]['world_xyz_mm'][0] += 3
        report = evaluate_calibration(self.selection, self.poses, self.calibration, self.independent, tolerance_mm=4)
        self.assertEqual(report['status'], 'partially_measured')
        self.assertAlmostEqual(report['independent']['rms_error_mm'], np.sqrt(3))
        self.assertEqual(report['independent']['point_count'], 3)
        self.assertIsNone(report['cross_sweep']['max_error_mm'])
        self.assertEqual(report['acceptance'], 'not_assessed_incomplete_evidence')
        with self.assertRaisesRegex(ValueError, '标定绑定'):
            self.evaluate()

    def test_cross_sweep_only_and_incomplete_independent_set_do_not_pass(self):
        self.independent['points'][0]['world_xyz_mm'][0] = None
        report = self.evaluate(tolerance_mm=1)
        self.assertEqual(report['status'], 'partially_measured')
        self.assertEqual(report['independent']['point_count'], 0)
        self.assertEqual(report['cross_sweep']['point_count'], 3)
        self.assertIsNone(report['independent']['rms_error_mm'])

    def test_four_sources_localize_one_offset_and_use_all_pairs(self):
        case = four_source_case()
        case[2]['bindings'][3]['T_W_from_tracking_reference'][0][3] += 5
        pair = case[4]['pairs'][1]
        pair['b'], pair['a'] = pair['a'], pair['b']
        report = evaluate_calibration(*case)
        self.assertAlmostEqual(report['cross_sweep']['rms_error_mm'], np.sqrt(12.5))
        self.assertEqual([g['max_error_mm'] for g in report['by_sweep_pair']], [0, 5, 0, 5])
        self.assertEqual(report['independent']['max_error_mm'], 0)

    def test_missing_source_keeps_empty_groups_na(self):
        case = four_source_case()
        case[4]['pairs'] = case[4]['pairs'][:2]
        report = evaluate_calibration(*case, tolerance_mm=1)
        self.assertEqual(report['status'], 'partially_measured')
        self.assertEqual([g['rms_error_mm'] for g in report['by_sweep_pair']], [0, 0, None, None])

    def test_direct_probe_calibration_and_double_mount(self):
        self.calibration['pose_frame'] = 'probe'
        self.calibration['T_P_from_I'] = self.calibration.pop('T_E_from_I')
        self.assertEqual(self.evaluate()['independent']['max_error_mm'], 0)
        self.calibration['T_E_from_P'] = np.eye(4).tolist()
        with self.assertRaisesRegex(ValueError, '再次应用'):
            self.evaluate()

    def test_same_landmark_at_a_different_pixel_stays_in_fit_set(self):
        fit = dict(self.independent['points'][0], observation_id='new-id', pixel_uv=[1, 4])
        self.calibration['fit_observations'] = [fit]
        with self.assertRaisesRegex(ValueError, '拟合与验证'):
            self.evaluate()

    def test_incompatible_mounts_and_contradictory_world_mapping(self):
        self.calibration['bindings'][1]['tracking_reference_id'] = 'R0'
        with self.assertRaisesRegex(ValueError, '变换不一致'):
            self.evaluate()
        self.calibration['bindings'][1]['mounting_id'] = 'remounted'
        with self.assertRaisesRegex(ValueError, '安装记录'):
            self.evaluate()


if __name__ == '__main__':
    unittest.main()
