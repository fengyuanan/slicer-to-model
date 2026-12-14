"""Replay the frozen round-one PLUS phantom as two known-geometry sources."""

import argparse
import csv
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import SimpleITK as sitk

from core.io import digest, read_json, write_image, write_json
from .phantom import synthetic_sweep
from .plus import PlusSegment, prepare_segments, run_plus_segments, write_sequence
from .reconstruction import Grid, frames


def read_sequence(path):
    with path.open('rb') as file:
        header = {}
        for line in iter(file.readline, b''):
            key, value = line.decode('ascii').strip().split(' = ', 1)
            header[key] = value
            if key == 'ElementDataFile':
                break
        np.testing.assert_equal(header['ElementDataFile'], 'LOCAL')
        np.testing.assert_equal(header['ElementType'], 'MET_FLOAT')
        size = np.fromstring(header['DimSize'], dtype=int, sep=' ')
        pixels = np.fromfile(file, dtype='<f4').reshape(tuple(size[::-1]))
    return header, pixels


def make_segments(out, reference, baseline):
    sweep, _ = synthetic_sweep(61)
    np.testing.assert_equal(sweep.metadata, baseline['source'])
    with np.load(reference/baseline['frame_transforms']) as saved:
        np.testing.assert_array_equal(saved['frame_id'], sweep.ids)
        np.testing.assert_array_equal(saved['frame_time_s'], sweep.times)
        np.testing.assert_array_equal(saved['selected'], sweep.ids != 30)
        matrices = saved['T_W_from_cropped_pixel'].copy()
    images = np.stack([image for _, image in frames(sweep, np.ones(61, dtype=bool))])
    _, frozen_pixels = read_sequence(reference/baseline['plus']['files']['sequence'])
    np.testing.assert_array_equal(images[sweep.ids != 30], frozen_pixels)
    segments, source_map = [], []
    # 第二段 R 的 x 方向平移 2 mm，绕 x 转 90°。整数轴变换便于逐位重放。
    second = np.array([[1., 0, 0, 2], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]])
    for segment_id, (lo, hi, transform) in enumerate(((0, 31, np.eye(4)), (31, 61, second))):
        local = np.linalg.inv(transform) @ matrices[lo:hi]

        def batches(lo=lo, hi=hi):
            yield 0, images[lo:hi]

        source = out/f'source_{segment_id}.mha'
        part = replace(sweep, ids=np.arange(hi-lo), times=sweep.times[lo:hi].copy(),
                       end_poses=np.linalg.inv(transform) @ sweep.end_poses[lo:hi],
                       reasons=sweep.reasons[lo:hi].copy(), batches=batches,
                       metadata=dict(kind='analytic phantom partition', parent_manifest=str(reference/'manifest.json')))
        write_sequence(source, part, np.ones(hi-lo, dtype=bool), local)
        selected = sweep.ids[lo:hi] != 30
        segments.append(PlusSegment(source, part, selected, local, transform))
        source_map.append(dict(segment_index=segment_id, file=source.name, local_frame_ids=part.ids.tolist(),
                               parent_frame_ids=sweep.ids[lo:hi].tolist(), source_times_s=part.times.tolist(),
                               heldout_local_ids=part.ids[~selected].tolist()))
    return segments, source_map, matrices


def verify_replay(path, reference_path, sweep, selected, matrices, index):
    header, pixels = read_sequence(path)
    original, original_pixels = read_sequence(reference_path)
    count = int(selected.sum())
    np.testing.assert_array_equal(pixels, original_pixels)
    actual_matrices, original_matrices, actual_times = [], [], []
    for j, i in enumerate(np.flatnonzero(selected)):
        prefix = f'Seq_Frame{j:04d}_'
        row = index['frames'][i]
        np.testing.assert_equal(int(header[prefix+'SourceFrameId']), row['frame_id'])
        np.testing.assert_equal(header[prefix+'SourceSha256'], row['source_sha256'])
        np.testing.assert_equal(int(header[prefix+'SourceSweepId']), row['sweep_id'])
        np.testing.assert_equal(int(header[prefix+'SourceSegmentIndex']), row['segment_index'])
        np.testing.assert_equal(row['sequence_index'], j)
        np.testing.assert_equal(header[prefix+'ImageStatus'], 'OK')
        np.testing.assert_equal(header[prefix+'ImageToReferenceTransformStatus'], 'OK')
        actual_matrices.append(np.fromstring(header[prefix+'ImageToReferenceTransform'], sep=' ').reshape(4, 4))
        original_matrices.append(np.fromstring(original[prefix+'ImageToReferenceTransform'], sep=' ').reshape(4, 4))
        actual_times.append(float(header[prefix+'Timestamp']))
        np.testing.assert_equal(header[prefix+'Timestamp'], original[prefix+'Timestamp'])
    np.testing.assert_equal(count, 60)
    np.testing.assert_equal(len(pixels), count)
    np.testing.assert_array_equal(actual_matrices, original_matrices)
    np.testing.assert_allclose(actual_matrices, matrices[selected], rtol=1e-15, atol=0)
    np.testing.assert_allclose(actual_times, sweep.times[selected], rtol=0, atol=5.1e-13)
    np.testing.assert_equal(index['frames'][30]['sequence_index'], None)
    keys = [(row['source_sha256'], row['sweep_id'], row['frame_id']) for row in index['frames']]
    np.testing.assert_equal(len(set(keys)), 61)
    return dict(sequence_frames=count, pixels_exact=True, transforms_exact_to_frozen_sequence=True,
                timestamps_exact_to_frozen_sequence=True, unique_source_keys=len(set(keys)),
                repeated_local_frame_ids=30, excluded_parent_frame_ids=[30],
                max_timestamp_error_s=float(np.max(np.abs(actual_times-sweep.times[selected]))),
                max_matrix_element_error=float(np.max(np.abs(actual_matrices-matrices[selected]))))


def compare_outputs(out, reference, plus, baseline):
    comparisons = {}
    for kind in ('grayscale', 'weight', 'interpolation_support', 'direct_sampling'):
        actual = sitk.ReadImage(str(out/plus['files'][kind]))
        frozen = sitk.ReadImage(str(reference/baseline['plus']['files'][kind]))
        np.testing.assert_equal(actual.GetSize(), frozen.GetSize())
        np.testing.assert_equal(actual.GetOrigin(), frozen.GetOrigin())
        np.testing.assert_equal(actual.GetSpacing(), frozen.GetSpacing())
        np.testing.assert_equal(actual.GetDirection(), frozen.GetDirection())
        np.testing.assert_equal(actual.GetPixelID(), frozen.GetPixelID())
        a, b = sitk.GetArrayFromImage(actual), sitk.GetArrayFromImage(frozen)
        comparisons[kind] = dict(different_voxels=int((a != b).sum()),
                                 max_absolute_error=float(np.max(np.abs(a.astype(float)-b))),
                                 dtype=str(a.dtype), voxel_count=a.size, geometry_exact=True)
        np.testing.assert_array_equal(a, b, err_msg=kind)
    return comparisons


def audit_zero_weight(out, reference, plus, baseline):
    paths = plus['files']
    image = sitk.ReadImage(str(out/paths['grayscale']))
    gray = sitk.GetArrayFromImage(image)
    weight = sitk.GetArrayFromImage(sitk.ReadImage(str(out/paths['weight'])))
    support = sitk.GetArrayFromImage(sitk.ReadImage(str(out/paths['interpolation_support']))) != 0
    direct = sitk.GetArrayFromImage(sitk.ReadImage(str(out/paths['direct_sampling']))) != 0
    np.testing.assert_array_equal(support, weight > 0)
    suspect = (gray != 0) & (weight == 0)
    unknown = ~direct & ~support
    count = int(suspect.sum())
    np.testing.assert_equal(count, baseline['plus']['observation']['nonzero_grayscale_without_positive_weight_voxels'])
    np.testing.assert_equal(count, 813)
    write_image(out/'zero_weight_nonzero_gray.mha', suspect.astype(np.uint8), image)
    write_image(out/'sampling_unknown_B.mha', unknown.astype(np.uint8), image)
    with (out/'zero_weight_nonzero_gray.csv').open('w', newline='', encoding='utf-8') as file:
        writer = csv.writer(file)
        writer.writerow(['x', 'y', 'z', 'world_x_mm', 'world_y_mm', 'world_z_mm', 'grayscale',
                         'exported_weight', 'direct_sampling_estimate', 'sampling_unknown'])
        for z, y, x in np.argwhere(suspect):
            xyz = tuple(map(int, (x, y, z)))
            writer.writerow([*xyz, *image.TransformIndexToPhysicalPoint(xyz), float(gray[z, y, x]),
                             int(weight[z, y, x]), int(direct[z, y, x]), int(unknown[z, y, x])])
    evidence = dict(count=count, grayscale_dtype=str(gray.dtype), exported_weight_dtype=str(weight.dtype),
                    grayscale_range=[float(gray[suspect].min()), float(gray[suspect].max())],
                    exported_weight_range=[int(weight.min()), int(weight.max())],
                    direct_sampling_estimate_voxels=int((suspect & direct).sum()),
                    sampling_unknown_voxels=int((suspect & unknown).sum()),
                    total_sampling_unknown_voxels=int(unknown.sum()),
                    all_four_arrays_identical_to_round_one=True,
                    interpolation='LINEAR', compounding='MEAN', fill_holes='OFF',
                    internal_accumulation_and_cause='unknown',
                    limitation='The uint16 exported weight does not expose internal fractional accumulation or conversion. '
                               'These files do not establish a cause for nonzero grayscale at zero exported weight. '
                               'Gray values alone do not change either coverage mask or unknown status.',
                    files=dict(mask='zero_weight_nonzero_gray.mha', voxel_table='zero_weight_nonzero_gray.csv',
                               sampling_unknown='sampling_unknown_B.mha'),
                    native_files={kind: dict(reference_sha256=digest(reference/baseline['plus']['files'][kind]),
                                             replay_sha256=digest(out/paths[kind])) for kind in ('grayscale', 'weight')})
    write_json(out/'zero_weight_audit.json', evidence)
    return evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plus', type=Path, required=True)
    parser.add_argument('--reference', type=Path, required=True, help='Read-only round-one output directory')
    parser.add_argument('--out', type=Path, required=True, help='New directory under this worktree outputs/')
    args = parser.parse_args()
    out = args.out.resolve()
    reference = args.reference.resolve()
    outputs = Path(__file__).resolve().parents[1]/'outputs'
    if outputs not in out.parents or out == reference or reference in out.parents or out in reference.parents:
        parser.error('--out 必须是本工作树 outputs/ 下与只读对照分离的新目录')
    out.mkdir(parents=True)
    baseline = read_json(reference/'manifest.json')
    reference_files = [reference/'manifest.json', reference/baseline['frame_transforms'],
                       *[reference/name for name in baseline['plus']['files'].values()]]
    hashes = {str(path): digest(path) for path in reference_files}
    manifest = dict(run_id=out.name, reference_manifest=str(reference/'manifest.json'),
                    invocation=[sys.executable, '-m', 'ultrasound.plus_multisegment_regression', *sys.argv[1:]],
                    requested_settings=dict(interpolation='LINEAR', compounding='MEAN', fill_holes=False),
                    geometry_source='round-one frozen analytic phantom; known synthetic rigid changes of source reference frame',
                    reference_sha256_before=hashes)
    try:
        np.testing.assert_equal(baseline['status'], 'passed')
        segments, manifest['source_partitions'], original_matrices = make_segments(out, reference, baseline)
        sweep, selected, matrices, index = prepare_segments(segments)
        np.testing.assert_array_equal(matrices, original_matrices)
        # 在变换后的三轴上验证单位长度和右手方向，检查已知地标的平移。
        np.testing.assert_allclose(np.linalg.norm(matrices[:, :3, :3], axis=1), 1, atol=1e-12, rtol=0)
        np.testing.assert_allclose(np.linalg.det(matrices[:, :3, :3]), 1, atol=1e-12, rtol=0)
        np.testing.assert_array_equal(segments[1].T_W_from_reference @ [1, 2, 3, 1], [3, -3, 2, 1])
        frozen_grid = baseline['plus']['grid']
        grid = Grid(np.asarray(frozen_grid['origin_xyz_mm']), tuple(frozen_grid['size_xyz']),
                    frozen_grid['spacing_xyz_mm'][0])
        _, _, _, plus = run_plus_segments(args.plus.resolve(), out, segments, grid)
        manifest['plus'] = plus
        np.testing.assert_equal(plus['fused_frames'], 60)
        np.testing.assert_equal(plus['version'], baseline['plus']['version'])
        manifest['sequence_verification'] = verify_replay(out/plus['files']['sequence'],
            reference/baseline['plus']['files']['sequence'], sweep, selected, matrices, index)
        manifest['voxel_comparison'] = compare_outputs(out, reference, plus, baseline)
        manifest['zero_weight_audit'] = audit_zero_weight(out, reference, plus, baseline)
        manifest['geometry_verification'] = dict(world_matrices_exact=True, right_handed=True,
            pixel_axis_lengths_mm=[1, 1, 1], known_landmark_R_mm=[1, 2, 3], known_landmark_W_mm=[3, -3, 2])
        np.testing.assert_equal({str(path): digest(path) for path in reference_files}, hashes)
        manifest.update(status='passed', reference_files_unchanged=True)
    except (OSError, RuntimeError, ValueError, AssertionError) as err:
        manifest.update(status='failed', error=str(err))
        raise
    finally:
        write_json(out/'manifest.json', manifest)
    print(f'{out} | 2 源 61 帧，融合 60 帧，留出 #30 | 四类体逐体素一致 | 813 体素原因未知')


if __name__ == '__main__':
    main()
