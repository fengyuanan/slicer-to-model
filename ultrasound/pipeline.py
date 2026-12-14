import csv
import subprocess
import sys
from collections import Counter
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
import h5py
from PIL import Image

from core.io import digest, write_json
from .geometry import calibrated_poses, pose_quaternions
from .phantom import structures
from .plus import run_plus
from .probability import fuse_predictions, write_phantom_predictions
from .reconstruction import Grid, KernelConfig, compound, difference, frames, holdout_error
from .segmentation import export_masks


def versions():
    git = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=Path(__file__).resolve().parent, capture_output=True, text=True)
    root = Path(__file__).resolve().parent.parent
    sources = {str(path.relative_to(root)): digest(path)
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


def describe(out, sweep, calibration, digest=None):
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
    manifest = dict(**sweep.metadata, local_sha256=digest, sweep_id=sweep.sweep_id, selected_frames=len(valid),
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
    arrays = dict(frame_id=sweep.ids, sweep_id=np.full(len(valid), sweep.sweep_id), frame_time_s=sweep.times,
                  valid_pose=valid, status=sweep.reasons, T_W_from_E=sweep.end_poses,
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


def plot_views(path, results, grid):
    from matplotlib.figure import Figure
    fig = Figure(figsize=(10, 3.3*len(results)), layout='constrained')
    axes = fig.subplots(len(results), 3, squeeze=False)
    volume, coverage = results['A']
    lo, hi = np.percentile(volume[coverage], [1, 99])
    cmap = __import__('matplotlib').colormaps['gray'].with_extremes(bad='#34344b')
    for row, (name, (data, seen)) in enumerate(results.items()):
        masked = np.ma.array(data, mask=~seen)
        origin = grid.origin
        for axis, (label, dims) in enumerate([('XY', (0, 1)), ('XZ', (0, 2)), ('YZ', (1, 2))]):
            mid = data.shape[axis]//2
            extent = [edge for d in dims for edge in (origin[d]-grid.spacing/2, origin[d]+(grid.size[d]-0.5)*grid.spacing)]
            ax = axes[row, axis]
            ax.imshow(masked.take(mid, axis=axis), origin='lower', extent=extent, cmap=cmap,
                      vmin=lo, vmax=max(hi, lo+1), interpolation='nearest')
            ax.set(title=f'{name}   {label}', xlabel=f'{label[0]} (mm)', ylabel=f'{label[1]} (mm)')
    fig.savefig(path, dpi=120)


def run(out, sweep, calibration, *, inspect=False, digest=None, spacing=1., method='nearest', plus=None,
        reference=None, holdout_count=0, smooth_iterations=0, reduction=0., kernel=None,
        order='forward', seed=42, fuse_labels=False):
    valid = sweep.reasons == 'ok'
    indices = np.flatnonzero(valid)
    if not inspect and calibration and (holdout_count < 0 or holdout_count >= len(indices)):
        raise ValueError(f'有效帧 {len(indices)}，需至少保留一帧用于融合')
    manifest, matrices = describe(out, sweep, calibration, digest)
    if inspect or matrices is None:
        print(f"{out} | {manifest['status']} | {valid.sum()}/{len(valid)} valid poses")
        return
    holdout = np.zeros(len(valid), bool)
    if holdout_count:
        # 取中间连续原始帧，边缘仍有已知采样可用于重投影。
        first = indices[(len(indices)-holdout_count)//2]
        holdout[first:first+holdout_count] = valid[first:first+holdout_count]
    selected = valid & ~holdout
    grid = Grid.from_planes(sweep.geometry, matrices[selected], spacing)
    results, elapsed = {}, {}
    plus_error = None
    if plus:
        try:
            t = perf_counter()
            plus_method = method if method in ('nearest', 'linear') else 'linear'
            grid, volume_b, coverage_b, manifest['plus'] = run_plus(plus, out, sweep, selected, matrices, grid, plus_method)
            manifest['plus']['interpolation'] = plus_method
            elapsed['B'] = perf_counter()-t
            results['B'] = (volume_b, coverage_b)
            grid.write(out/'coverage_B.mha', coverage_b.astype(np.uint8))
        except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as err:
            plus_error = str(err)
            manifest['plus_error'] = plus_error
    t = perf_counter()
    images = frames(sweep, selected)
    if order != 'forward':
        images = list(images)
        if order == 'reverse':
            images.reverse()
        elif order == 'shuffle':
            np.random.default_rng(seed).shuffle(images)
        else:
            raise ValueError(f'未知输入顺序 {order}')
    profile, observation = [], {}
    kernel = kernel or KernelConfig()
    if method in ('kernel', 'adaptive'):
        with h5py.File(out / 'kernel_features.h5', 'x') as features:
            volume, weight, total = compound(images, matrices, grid, method, kernel=kernel,
                                            profile=profile, features=features, observation=observation)
        manifest['kernel_features'] = 'kernel_features.h5'
        manifest['kernel_config'] = asdict(kernel)
    else:
        volume, weight, total = compound(images, matrices, grid, method, profile=profile, observation=observation)
    elapsed['A'] = perf_counter()-t
    coverage = weight > 0
    for name, array in [('volume_A', volume), ('weight_A', weight), ('sum_A', total), ('coverage_A', coverage.astype(np.uint8))]:
        grid.write(out/f'{name}.mha', array)
    grid.write(out / 'direct_samples_A.mha', observation['direct'].astype(np.uint8))
    grid.write(out / 'support_frames_A.mha', observation['frame_count'])
    for row in profile:
        row['frame_id'] = int(sweep.ids[row['frame_index']])
    with (out / 'per_frame.csv').open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=profile[0])
        writer.writeheader()
        writer.writerows(profile)
    times = [row['update_seconds'] for row in profile]
    manifest['performance_A'] = dict(update_median_seconds=float(np.median(times)),
                                    update_p95_seconds=float(np.percentile(times, 95)),
                                    scope='feature estimation, feature cache and voxel update; excludes frame IO and volume export',
                                    process_peak_memory_bytes=peak_memory_bytes(),
                                    peak_memory_scope='process lifetime including imports and input preparation')
    results = {'A': (volume, coverage), **results}
    if reference:
        x, y, z = [grid.origin[d] + np.arange(size)*grid.spacing for d, size in enumerate(grid.size)]
        xyz = (x[None, None, :], y[None, :, None], z[:, None, None])
        truth = reference(*xyz)
        grid.write(out/'reference.mha', truth)
        if target := manifest.get('ct_target'):
            grid.write(out / target['reference'], reference.label_at(*xyz).astype(np.uint8))
            write_phantom_predictions(out / target['frames'], sweep, matrices, target['label'], sample=reference.label_at)
            manifest['synthetic_frame_labels'] = target['frames']
    rows = []
    comparison = difference(volume, volume_b, coverage & coverage_b) if 'B' in results else None
    for branch, (data, seen) in results.items():
        row = dict(branch=branch, fused_frames=int(selected.sum()), invalid_frames=int((~valid).sum()),
                   coverage_fraction=float(seen.mean()), filled_fraction=0., wall_seconds=elapsed[branch],
                   reference_samples=None, reference_mae=None, reference_rmse=None,
                   holdout_samples=None, holdout_mae=None, holdout_rmse=None,
                   common_samples=None, ab_mae=None, ab_rmse=None)
        if reference:
            row.update({'reference_'+k: v for k,v in difference(data, truth, seen).items()})
        if holdout.any():
            row.update({'holdout_'+k:v for k,v in holdout_error(sweep, holdout, matrices, grid, data, seen).items()})
        if comparison is not None:
            row.update(common_samples=comparison['samples'], ab_mae=comparison['mae'], ab_rmse=comparison['rmse'])
        rows.append(row)
    with (out/'comparison.csv').open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows({k: 'NA' if v is None else v for k,v in row.items()} for row in rows)
    plot_views(out/'views.png', results, grid)
    if sweep.metadata['kind'] == 'analytic phantom':
        prediction_file = out / 'analytic_nodule_frames.h5'
        write_phantom_predictions(prediction_file, sweep, matrices)
        manifest['synthetic_frame_labels'] = prediction_file.name
        masks = structures(*xyz)
        for branch in results:
            export_masks(out, masks, 'analytic phantom ground truth', out/f'structures_{branch}', branch,
                         smooth_iterations, reduction, coordinate_frame=calibration.get('world_frame', 'W'))
    manifest.update(status='A_complete_B_failed' if plus_error else 'reconstructed', grid=grid.info(), fusion=method,
                    coordinate_frame=calibration.get('world_frame', 'W'), seed=seed, input_order=order,
                    processing_order_frame_ids=[row['frame_id'] for row in profile],
                    branch_fusion={'A': method, **({'B': plus_method} if 'B' in results else {})},
                    observation_semantics=dict(coverage='positive interpolation support weight',
                        direct_samples='nearest voxel associated with an input pixel; not exact center measurement',
                        support_frames='number of frames with positive kernel support at the voxel'),
                    compounding='mean', fill_holes=False, used_frames=sweep.ids[selected].tolist(),
                    holdout_frames=sweep.ids[holdout].tolist(), coverage='1 = observed, 0 = unknown',
                    reference_status='known reference on observed voxels' if reference else 'no independent reference',
                    branches=list(results), metrics=rows)
    manifest['performance_A']['process_peak_memory_bytes'] = peak_memory_bytes()
    manifest['performance_A']['peak_memory_scope'] = 'process lifetime through grayscale run; excludes later label fusion'
    write_json(out/'manifest.json', manifest)
    print(f"{out} | {manifest['status']} | {int(selected.sum())} frames | grid XYZ {grid.size} | {list(results)}")
    if plus_error:
        raise RuntimeError(f'PLUS 未完成，A 已保存。{plus_error}')

    if 'ct_target' in manifest:
        for branch in results:
            fuse_predictions(out, out / manifest['synthetic_frame_labels'], out / f'fused_{branch}',
                             branch, smooth_iterations, reduction)
    elif fuse_labels and sweep.metadata['kind'] == 'analytic phantom':
        thyroid = out / 'analytic_thyroid_frames.h5'
        write_phantom_predictions(thyroid, sweep, matrices, 'thyroid')
        for branch in results:
            fuse_predictions(out, prediction_file, out / f'fused_{branch}', branch)
            fuse_predictions(out, thyroid, out / f'fused_{branch}_thyroid', branch)


def peak_memory_bytes():
    if sys.platform == 'win32':
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [('cb', wintypes.DWORD), ('PageFaultCount', wintypes.DWORD)] + [
                (name, ctypes.c_size_t) for name in ('PeakWorkingSetSize', 'WorkingSetSize', 'QuotaPeakPagedPoolUsage',
                    'QuotaPagedPoolUsage', 'QuotaPeakNonPagedPoolUsage', 'QuotaNonPagedPoolUsage',
                    'PagefileUsage', 'PeakPagefileUsage')]

        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        query = ctypes.windll.psapi.GetProcessMemoryInfo
        query.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
        if not query(wintypes.HANDLE(-1), ctypes.byref(counters), counters.cb):
            raise ctypes.WinError()
        return int(counters.PeakWorkingSetSize)
    import resource
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if sys.platform == 'darwin' else value * 1024)
