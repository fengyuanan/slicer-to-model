"""Run the 61-frame analytic phantom with PLUS, holding out source frame 30."""

import argparse
import sys
from pathlib import Path

import numpy as np

from core.io import write_json
from .geometry import calibrated_poses
from .phantom import synthetic_sweep
from .plus import run_plus
from .reconstruction import Grid, difference, frames, holdout_error


def verify_sequence(path, sweep, selected, matrices):
    with path.open('rb') as file:
        header = {}
        for line in iter(file.readline, b''):
            key, value = line.decode('ascii').strip().split(' = ', 1)
            if key == 'ElementDataFile':
                break
            header[key] = value
        pixels = np.fromfile(file, dtype='<f4')

    expected_ids = np.r_[0:30, 31:61]
    rows, cols = sweep.geometry.active_shape
    np.testing.assert_array_equal(np.fromstring(header['DimSize'], dtype=int, sep=' '), [cols, rows, 60])
    np.testing.assert_equal(value, 'LOCAL')
    np.testing.assert_equal(header['ElementType'], 'MET_FLOAT')
    ordered_ids, ordered_times, ordered_matrices, expected_pixels = [], [], [], []
    for j, (_, image) in enumerate(frames(sweep, selected)):
        prefix = f'Seq_Frame{j:04d}_'
        ordered_ids.append(int(header[prefix+'SourceFrameId']))
        ordered_times.append(float(header[prefix+'Timestamp']))
        ordered_matrices.append(np.fromstring(header[prefix+'ImageToReferenceTransform'], sep=' ').reshape(4, 4))
        np.testing.assert_equal(header[prefix+'ImageStatus'], 'OK')
        np.testing.assert_equal(header[prefix+'ImageToReferenceTransformStatus'], 'OK')
        expected_pixels.append(image)
    np.testing.assert_array_equal(ordered_ids, expected_ids)
    np.testing.assert_allclose(ordered_times, expected_ids * 0.1, rtol=0, atol=5.1e-13)
    np.testing.assert_allclose(ordered_matrices, matrices[selected], rtol=1e-15, atol=0)
    np.testing.assert_array_equal(pixels.reshape(60, rows, cols), expected_pixels)
    return dict(frames=len(ordered_ids), first_timestamp_s=ordered_times[0], last_timestamp_s=ordered_times[-1],
                timestamp_gap_across_holdout_s=ordered_times[30]-ordered_times[29],
                order_and_ids_exact=True, float32_pixels_exact=True,
                max_timestamp_error_s=float(np.max(np.abs(ordered_times - sweep.times[selected]))),
                max_matrix_element_error=float(np.max(np.abs(ordered_matrices - matrices[selected]))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plus', required=True, type=Path, help='PLUS VolumeReconstructor executable')
    parser.add_argument('--out', required=True, type=Path, help='New directory under this worktree outputs/')
    args = parser.parse_args()
    out = args.out.resolve()
    outputs = Path(__file__).resolve().parents[1] / 'outputs'
    if outputs not in out.parents:
        parser.error('--out 必须位于本工作树的 outputs/ 下')
    out.mkdir(parents=True)

    sweep, signal = synthetic_sweep(61)
    holdout = sweep.ids == 30
    valid = sweep.reasons == 'ok'
    selected = valid & ~holdout
    calibration = dict(source='synthetic construction: E, P and I axes coincide', T_E_from_I=np.eye(4).tolist())
    matrices = calibrated_poses(sweep.end_poses, calibration) @ sweep.geometry.cropped_affine
    grid = Grid.from_planes(sweep.geometry, matrices[selected], 1.)
    executable = args.plus.resolve()
    transforms = out/'frame_transforms.npz'
    np.savez(transforms, frame_id=sweep.ids, frame_time_s=sweep.times, valid_pose=valid, selected=selected,
             holdout=holdout, T_W_from_cropped_pixel=matrices)
    manifest = dict(run_id=out.name, source=sweep.metadata, calibration=calibration,
                    invocation=[sys.executable, '-m', 'ultrasound.plus_regression', *sys.argv[1:]],
                    executable=str(executable), source_frames=len(sweep.ids), valid_pose_frames=int(valid.sum()),
                    used_frames=sweep.ids[selected].tolist(), holdout_frames=sweep.ids[holdout].tolist(),
                    frame_transforms=transforms.name,
                    requested_settings=dict(interpolation='LINEAR', compounding='MEAN', fill_holes=False))
    try:
        grid, volume, support, manifest['plus'] = run_plus(executable, out, sweep, selected, matrices, grid, 'linear')
        manifest['sequence_verification'] = verify_sequence(out/'tracked_frames.mha', sweep, selected, matrices)
        np.testing.assert_equal(manifest['plus']['fused_frames'], 60)
        np.testing.assert_equal(bool(manifest['plus']['version']), True, err_msg='PLUS 版本缺失')
        if not support.any() or not np.isfinite(volume).all():
            raise ValueError('PLUS 灰度体缺少有效插值支撑或包含非有限灰度')
        x, y, z = np.ogrid[:grid.size[0], :grid.size[1], :grid.size[2]]
        ox, oy, oz = grid.origin
        truth = signal(ox + x*grid.spacing, oy + y*grid.spacing, oz + z*grid.spacing).transpose(2, 1, 0)
        manifest['metrics'] = dict(reference_on_support=difference(volume, truth, support),
                                   holdout_full_support=holdout_error(sweep, holdout, matrices, grid, volume, support))
        manifest['status'] = 'passed'
    except (OSError, RuntimeError, ValueError, AssertionError) as err:
        manifest.update(status='failed', error=str(err))
        raise
    finally:
        write_json(out/'manifest.json', manifest)
    print(f'{out} | PLUS {manifest["plus"]["version"]} | 60 帧 | XYZ {grid.size}')


if __name__ == '__main__':
    main()
