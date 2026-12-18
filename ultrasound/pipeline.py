import subprocess
import sys
from collections import Counter
from importlib.metadata import version
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from PIL import Image

from core.io import digest as file_digest, read_json, write_json
from core.metrics import mask_metrics
from .geometry import calibrated_poses, pose_quaternions
from .phantom import structures
from .optimization import load_plus_run, optimize
from .plus import reconstruct_plus
from .probability import fuse_on_grid, write_phantom_predictions
from .reconstruction import difference, holdout_error
from .segmentation import export_masks
from .selection import frozen_split


def versions():
    git = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=Path(__file__).resolve().parent, capture_output=True, text=True)
    root = Path(__file__).resolve().parent.parent
    sources = {str(path.relative_to(root)): file_digest(path)
               for folder in ('core', 'ct', 'ultrasound') for path in sorted((root / folder).glob('*.py'))}
    return dict(python=sys.version.split()[0], packages={p: version(p) for p in ('numpy', 'scipy', 'h5py', 'SimpleITK')},
                source_sha256=sources,
                git_commit=git.stdout.strip() if git.returncode == 0 else None)


def picture(array):
    if array.dtype != np.uint8:
        lo, hi = np.percentile(array, [1, 99])
        array = np.uint8(np.clip((array-lo) * (255/max(hi-lo, 1e-6)), 0, 255))
    return Image.fromarray(array)


def plot_poses(path, sweep, pixel_matrices=None):
    from matplotlib.figure import Figure
    fig = Figure(figsize=(6, 5), layout='constrained')
    ax = fig.add_subplot(projection='3d')
    valid = sweep.reasons == 'ok'
    xyz = sweep.end_poses[valid, :3, 3]
    ax.plot(*xyz.T, color='#284577', label='Tracked origin')
    if pixel_matrices is not None and valid.any():
        from matplotlib import colormaps
        corners = sweep.geometry.corners(pixel_matrices[valid])
        order = np.unique(np.linspace(0, len(corners)-1, min(len(corners), 12), dtype=int))
        for j in order:
            poly = corners[j, [0, 1, 2, 3, 0]]
            ax.plot(*poly.T, color=colormaps['viridis'](j/max(len(corners)-1, 1)))
    ax.set(xlabel='W.X (mm)', ylabel='W.Y (mm)', zlabel='W.Z (mm)')
    ax.set_box_aspect(np.maximum([np.ptp(ax.get_xlim()), np.ptp(ax.get_ylim()), np.ptp(ax.get_zlim())], 1))
    ax.legend()
    fig.savefig(path, dpi=120)


def describe(out, sweep, calibration, selected, holdout, digest=None):
    out.mkdir(parents=True, exist_ok=False)
    valid = sweep.reasons == 'ok'
    sample_indices = set(np.linspace(0, len(valid)-1, min(len(valid), 5), dtype=int))
    for first, batch in sweep.batches():
        for i in sorted(j for j in sample_indices if first <= j < first+len(batch)):
            picture(batch[i-first]).save(out/f'frame_{sweep.ids[i]:05d}.png')
    g = sweep.geometry
    intervals = np.diff(sweep.times)
    status = dict(Counter(sweep.reasons.tolist()))
    finite_times = sweep.times[np.isfinite(sweep.times)]
    manifest = dict(run_id=out.name, kind=sweep.metadata['kind'], source=sweep.metadata,
                    local_sha256=digest, sweep_id=sweep.sweep_id, source_frames=len(valid),
                    valid_pose_frames=int(valid.sum()), frame_transforms='frame_transforms.npz',
                    coordinate_frame=calibration.get('world_frame', 'W') if calibration else None,
                    first_source_frame=int(sweep.ids[0]), last_source_frame=int(sweep.ids[-1]),
                    selected_time_range_s=finite_times[[0, -1]].tolist() if len(finite_times) else None,
                    frame_interval_median_s=float(np.nanmedian(intervals)) if np.isfinite(intervals).any() else None,
                    frame_interval_max_s=float(np.nanmax(intervals)) if np.isfinite(intervals).any() else None,
                    frame_status=status, dropped_fraction=float(1-valid.mean()), image_shape_vu=g.shape,
                    first_valid_row=g.first_row, T_I_from_original_pixel=g.image_from_pixel.tolist(),
                    image_geometry='XYZ mm; u is column, v is row. The matrix includes pixel spacing.',
                    world_units='mm', transforms='column vectors; T_W_from_E @ T_E_from_P @ T_P_from_I',
                    pose_fields=dict(translation_mm='origin of E in W, XYZ in mm',
                                     rotation_xyzw='E to W unit quaternion, x y z w; sign continuous across valid frames',
                                     invalid='NaN for translation, quaternion and T_W_from_E where valid_pose is false'),
                    calibration=calibration, status='synchronized' if calibration else 'awaiting_extrinsic_calibration',
                    software=versions(), command=[sys.executable, '-m', 'ultrasound', *sys.argv[1:]])
    if calibration and 'binding' in calibration:
        manifest['transforms'] = ('T_W_from_E already includes T_W_from_tracking_reference; '
                                  'E denotes the tracked body: ' + calibration['pose_frame'] +
                                  '. T_W_from_I = T_W_from_E @ T_E_from_I (combined or two-stage)')
    arrays = dict(frame_id=sweep.ids, sweep_id=np.full(len(valid), sweep.sweep_id), frame_time_s=sweep.times,
                  valid_pose=valid, selected=selected, holdout=holdout, status=sweep.reasons,
                  T_W_from_E=sweep.end_poses,
                  translation_mm=sweep.end_poses[:, :3, 3], rotation_xyzw=pose_quaternions(sweep.end_poses, valid),
                  T_I_from_original_pixel=g.image_from_pixel)
    pixel_matrices = None
    if calibration:
        poses = calibrated_poses(sweep.end_poses, calibration)
        pixel_matrices = poses @ g.cropped_affine
        arrays.update(T_W_from_I=poses, T_W_from_cropped_pixel=pixel_matrices)
    np.savez(out/'frame_transforms.npz', **arrays)
    plot_poses(out/'tracked_planes.png' if calibration else out/'end_effector_trajectory.png', sweep, pixel_matrices)
    write_json(out/'manifest.json', manifest)
    return manifest, pixel_matrices


def fuse_run(run, predictions, out, reduction=0.):
    """只允许实际融合帧贡献标签；同一仿体的留出帧不进入概率累积。"""
    plus_run = load_plus_run(run / 'manifest.json')
    manifest = plus_run.manifest
    index = plus_run.provenance.get('sequence_index')
    with np.load(plus_run.files['frame_transforms']) as archive:
        matrices = archive['T_W_from_cropped_pixel']
        selected = np.flatnonzero(archive['selected'])
        if index is not None:
            records = [dict(index['frames'][i], image_shape_vu=plus_run.provenance['image_shape_vu'],
                            first_valid_row=plus_run.provenance['first_valid_row'],
                            T_W_from_cropped_pixel=matrices[i]) for i in selected]
        else:
            source = manifest['source']
            ids = archive['frame_id']
            records = [dict(source_sha256=None if source.get('synthetic_source') else
                            (source.get('source_sha256') or manifest.get('local_sha256')),
                            synthetic_source=source.get('synthetic_source'), sweep_id=manifest['sweep_id'],
                            frame_id=int(ids[i]), image_shape_vu=manifest['image_shape_vu'],
                            first_valid_row=manifest['first_valid_row'], T_W_from_cropped_pixel=matrices[i])
                       for i in selected]
    return fuse_on_grid(run, predictions, records, out, reduction=reduction,
                        coordinate_frame=manifest.get('coordinate_frame', 'W'))


def ct_metrics(out, target, spacing):
    # 同一个 CT 标注的几何还原，分别报告整张网格及有标签支撑的范围。
    labels = read_json(out / 'fused/structures/structures.json')
    record = labels['structures'][target['label']]

    def mask(path):
        return sitk.GetArrayFromImage(sitk.ReadImage(str(path))) != 0

    truth = mask(out / target['reference'])
    foreground = mask(out / 'fused/structures' / record['mask'])
    observed = mask(out / 'fused/structures' / record['coverage'])
    supported = truth & observed
    count, seen = int(truth.sum()), int(supported.sum())
    full = mask_metrics(foreground, truth, spacing)
    return dict(source='same CT mask resampled on the reconstruction grid', sha256=target['sha256'],
                reference_voxels=count, observed_reference_voxels=seen,
                reference_coverage=seen / count if count else None,
                full_grid=full, observed=full if count == seen else mask_metrics(foreground, supported, spacing))


def run(out, sweep, calibration, *, inspect=False, digest=None, spacing=1., plus=None,
        reference=None, holdout_count=0, reduction=0., fuse_labels=False, selection=None):
    valid = sweep.reasons == 'ok'
    indices = np.flatnonzero(valid)
    reconstruct = not inspect and bool(calibration)
    if reconstruct and not 0 <= holdout_count < len(indices):
        raise ValueError(f'有效帧 {len(indices)}，需至少保留一帧用于融合')
    if selection:
        if holdout_count:
            raise ValueError('不能更改冻结的留出集')
        plan = read_json(selection)
        selected, holdout = frozen_split(plan, sweep, digest)
    else:
        holdout = np.zeros_like(valid)
        start = (len(indices) - holdout_count) // 2
        holdout[indices[start:start + holdout_count]] = True
        selected = valid & ~holdout
    if not reconstruct:
        selected[:] = False
    manifest, matrices = describe(out, sweep, calibration, selected, holdout, digest)
    if selection:
        manifest['selection'] = dict(run_id=plan['run_id'], sha256=file_digest(selection),
                                     holdout_frames=sweep.ids[holdout].tolist())
        write_json(out / 'manifest.json', manifest)
    if not reconstruct:
        print(f"{out} | {manifest['status']} | {valid.sum()}/{len(valid)} valid poses")
        return
    manifest.update(used_frames=sweep.ids[selected].tolist(), holdout_frames=sweep.ids[holdout].tolist(),
                    requested_settings=dict(interpolation='LINEAR', compounding='MEAN', fill_holes=False))
    path = out / 'manifest.json'
    try:
        grid, volume, coverage, meta = reconstruct_plus(plus, out, sweep, selected, matrices, spacing)
        manifest.update(status='passed', plus=meta, grid=meta['grid'])
        write_json(path, manifest)
        baseline = load_plus_run(path).baseline
        result = optimize(baseline, enabled=False)
        sitk.WriteImage(result.prediction_mask, str(out / 'prediction_mask.mha'), True)
        manifest['optimization'] = dict(enabled=result.enabled, skip_reason=result.skip_reason,
                                        prediction_mask='prediction_mask.mha', weights_loaded=False,
                                        prediction_voxels=0, valid_region=None)
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as err:
        manifest.update(status='failed', error=str(err))
        write_json(path, manifest)
        raise
    if holdout.any():
        manifest['holdout_full_support'] = holdout_error(sweep, holdout, matrices, grid, volume, coverage)
    write_json(path, manifest)
    print(f"{out} | PLUS {meta['version']} | {meta['fused_frames']} frames | grid XYZ {grid.size}")
    if reference is None:
        return

    x, y, z = [grid.origin[d] + np.arange(size)*grid.spacing for d, size in enumerate(grid.size)]
    xyz = (x[None, None, :], y[None, :, None], z[:, None, None])
    truth = reference(*xyz)
    grid.write(out / 'reference.mha', truth)
    manifest['reference_on_support'] = difference(volume, truth, coverage)
    target = sweep.metadata.get('ct_target')
    predictions = []
    if target:
        grid.write(out / target['reference'], reference.label_at(*xyz).astype(np.uint8))
        predictions.append(out / target['frames'])
        write_phantom_predictions(predictions[0], sweep, matrices, target['label'], sample=reference.label_at)
        manifest['ct_target'] = target
    elif sweep.metadata['kind'] == 'analytic phantom':
        if fuse_labels:
            for name in ('thyroid', 'nodule'):
                predictions.append(out / f'analytic_{name}_frames.h5')
                write_phantom_predictions(predictions[-1], sweep, matrices, name)
        else:
            export_masks(out, structures(*xyz), 'analytic voxel centers', out / 'structures',
                         branch='B', reduction=reduction, validation_status='synthetic_reference')
            manifest['structures'] = 'structures/structures.json'
    if predictions:
        manifest['synthetic_frame_labels'] = [p.name for p in predictions]
        fuse_run(out, predictions, out / 'fused', reduction)
        manifest['structures'] = 'fused/structures/structures.json'
        if target:
            manifest['ct_reference'] = ct_metrics(out, target, grid.spacing)
    write_json(path, manifest)
