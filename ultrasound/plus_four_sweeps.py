"""Known-geometry four-sweep PLUS regression with source-local holdouts."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import SimpleITK as sitk

from core.io import digest, write_json
from .phantom import synthetic_sweep
from .plus import PlusSegment, prepare_segments, reconstruct_plus, run_plus_segments
from .plus_multisegment_regression import compare_outputs, read_sequence
from .reconstruction import Grid, difference, frames, holdout_error, pixel_positions


def make_four_sweeps(out):
    base, signal = synthetic_sweep(61)
    poses = base.end_poses
    rotations = [np.eye(3), np.array([[0., -1, 0], [1, 0, 0], [0, 0, 1]]),
                 np.diag([-1., -1, 1]), np.array([[0., 1, 0], [-1, 0, 0], [0, 0, 1]])]
    segments, partitions, known_world_matrices = [], [], []
    for segment_id, rotation in enumerate(rotations):
        world = np.eye(4)
        world[:3, :3] = rotation
        world_poses = world @ poses
        world_matrices = world_poses @ base.geometry.cropped_affine
        known_world_matrices.append(world_matrices)
        images = np.stack([signal(*np.moveaxis(pixel_positions(m, base.geometry.active_shape), -1, 0))
                           for m in world_matrices])
        reference = np.eye(4)
        reference[:3, :3] = rotations[(segment_id+1) % 4]
        reference[:3, 3] = [2*segment_id, -3*segment_id, segment_id]
        local_poses = np.linalg.inv(reference) @ world_poses
        local_matrices = np.linalg.inv(reference) @ world_matrices
        invalid = 5*(segment_id+1)
        reasons = np.full(61, 'ok', dtype='U20')
        reasons[invalid] = 'missing_pose'
        local_poses[invalid] = np.nan
        local_matrices[invalid] = np.nan
        times = base.times + 10*segment_id
        selected = (base.ids != 30) & (reasons == 'ok')
        source = out/f'source_{segment_id}.npz'
        np.savez(source, images=images, frame_id=base.ids, frame_time_s=times, reasons=reasons, selected=selected,
                 T_reference_from_E=local_poses, T_reference_from_cropped_pixel=local_matrices,
                 T_W_from_reference=reference)

        def batches(images=images):
            yield 0, images

        sweep = replace(base, sweep_id=0, times=times, end_poses=local_poses, reasons=reasons, batches=batches,
                        metadata=dict(kind='analytic four-direction phantom', source_file=source.name))
        segments.append(PlusSegment(source, sweep, selected, local_matrices, reference))
        partitions.append(dict(segment_index=segment_id, source_file=source.name, source_sha256=digest(source),
                               source_frames=61, candidate_frames=59, holdout_frame_id=30,
                               artificially_invalid_frame_id=invalid, direction_deg=90*segment_id,
                               timestamp_range_s=times[[0, -1]].tolist(), T_W_from_reference=reference.tolist()))
    return segments, partitions, signal, np.concatenate(known_world_matrices)


def verify_sequence(path, sweep, selected, matrices, index):
    header, pixels = read_sequence(path)
    expected_pixels = []
    actual_keys, expected_keys, counts = [], [], [0]*4
    max_matrix_error = max_time_error = 0.
    for j, (i, image) in enumerate(frames(sweep, selected)):
        prefix = f'Seq_Frame{j:04d}_'
        row = index['frames'][i]
        key = (header[prefix+'SourceSha256'], int(header[prefix+'SourceSweepId']), int(header[prefix+'SourceFrameId']))
        expected = (row['source_sha256'], row['sweep_id'], row['frame_id'])
        actual_keys.append(key)
        expected_keys.append(expected)
        np.testing.assert_equal(header[prefix+'ImageToReferenceTransformStatus'], 'OK')
        np.testing.assert_equal(int(header[prefix+'SourceSegmentIndex']), row['segment_index'])
        np.testing.assert_equal(row['sequence_index'], j)
        transform = np.fromstring(header[prefix+'ImageToReferenceTransform'], sep=' ').reshape(4, 4)
        np.testing.assert_allclose(transform, matrices[i], atol=1e-13, rtol=0)
        timestamp = float(header[prefix+'Timestamp'])
        np.testing.assert_allclose(timestamp, sweep.times[i], atol=5.1e-13, rtol=0)
        max_matrix_error = max(max_matrix_error, float(np.max(abs(transform-matrices[i]))))
        max_time_error = max(max_time_error, abs(timestamp-sweep.times[i]))
        counts[row['segment_index']] += 1
        expected_pixels.append(image)
    np.testing.assert_equal(actual_keys, expected_keys)
    np.testing.assert_array_equal(pixels, expected_pixels)
    forbidden = {(r['source_sha256'], r['sweep_id'], r['frame_id']) for r in index['frames'] if r['sequence_index'] is None}
    leaked = set(actual_keys) & forbidden
    np.testing.assert_equal(len(leaked), 0)
    np.testing.assert_equal(counts, [59]*4)
    np.testing.assert_equal(len(set(actual_keys)), 236)
    return dict(actual_frames=len(pixels), per_segment=counts, unique_selected_keys=len(set(actual_keys)),
                leaked_holdout_or_invalid_keys=len(leaked), excluded_keys=len(forbidden),
                pixels_exact=True, source_keys_and_order_exact=True, max_matrix_error=max_matrix_error,
                max_timestamp_error_s=max_time_error)


def run_regression(executable, out):
    segments, partitions, signal, known_world = make_four_sweeps(out)
    sweep, selected, matrices, index = prepare_segments(segments)
    np.testing.assert_allclose(matrices[selected], known_world[selected], atol=1e-13, rtol=0)
    np.testing.assert_allclose(np.linalg.norm(matrices[selected, :3, :3], axis=1), 1, atol=1e-12, rtol=0)
    np.testing.assert_allclose(np.linalg.det(matrices[selected, :3, :3]), 1, atol=1e-12, rtol=0)
    grid = Grid.from_planes(sweep.geometry, matrices[selected], 1.)
    reference = out/'same_input_flat'
    _, _, _, flat_meta = reconstruct_plus(executable, reference, sweep, selected, matrices, 1.)
    actual, volume, support, meta = run_plus_segments(executable, out, segments, grid)
    verification = verify_sequence(out/meta['files']['sequence'], sweep, selected, matrices, index)
    comparison = compare_outputs(out, reference, meta, dict(plus=flat_meta))
    x, y, z = np.ogrid[:actual.size[0], :actual.size[1], :actual.size[2]]
    ox, oy, oz = actual.origin
    truth = signal(ox+x, oy+y, oz+z).transpose(2, 1, 0)
    holdout_metrics = []
    for segment_id in range(4):
        mask = np.zeros(len(sweep.ids), dtype=bool)
        mask[segment_id*61+30] = True
        holdout_metrics.append(dict(segment_index=segment_id, total_pixels=2565,
                                   **holdout_error(sweep, mask, matrices, actual, volume, support)))
    weights = sitk.GetArrayFromImage(sitk.ReadImage(str(out/meta['files']['weight'])))
    direct = sitk.GetArrayFromImage(sitk.ReadImage(str(out/meta['files']['direct_sampling']))) != 0
    report = dict(status='passed', input_kind='known synthetic geometry only', source_frames=244,
                  valid_pose_frames=240, holdout_frames=4, artificially_invalid_frames=4, actual_plus_frames=236,
                  source_partitions=partitions, plus=meta, sequence_verification=verification,
                  geometry_verification=dict(right_handed=True, pixel_axis_lengths_mm=[1, 1, 1],
                      max_world_transform_error=float(np.max(abs(matrices[selected]-known_world[selected])))),
                  same_effective_input_comparison=comparison,
                  metrics=dict(analytic_on_positive_weight=difference(volume, truth, support), holdout_full_support=holdout_metrics),
                  observations=dict(total_voxels=volume.size, positive_weight_voxels=int(support.sum()),
                      direct_sampling_estimate_voxels=int(direct.sum()), unknown_voxels=int((~direct & ~support).sum()),
                      nonzero_gray_zero_weight_voxels=int(((volume != 0) & (weights == 0)).sum())),
                  limitations='Artificial missing poses test exclusion. Source directions and reference transforms are analytically known, not measured calibration.')
    write_json(out/'manifest.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plus', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    if Path(__file__).resolve().parents[1]/'outputs' not in out.parents:
        parser.error('--out 必须位于本工作树 outputs/ 下')
    out.mkdir(parents=True)
    try:
        report = run_regression(args.plus.resolve(), out)
    except (OSError, RuntimeError, ValueError, AssertionError) as err:
        write_json(out/'manifest.json', dict(status='failed', error=str(err)))
        raise
    print(f'{out} | 四段 244 帧，融合 {report["actual_plus_frames"]} | 泄漏 0 | 四类体逐体素一致')


if __name__ == '__main__':
    main()
