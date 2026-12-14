"""将逐帧组织概率投至已有重建的物理网格，再提取可观察的组织表面。"""
import h5py
import numpy as np
import SimpleITK as sitk

from core.io import read_json, write_json
from core.metrics import mask_metrics
from .reconstruction import Grid, KernelConfig, VolumeAccumulator, compound
from .segmentation import LABELS, export_masks


def write_phantom_predictions(path, sweep, pixel_matrices, label='nodule', *, sample=None):
    """在每张斜切片上采样参考组织，生成可复用的 0/1 概率输入。"""
    from .phantom import structures
    from .reconstruction import pixel_positions

    source = f'analytic {label} sampled on each synthetic plane' if sample is None else f'CT mask reslices: {label}'
    with h5py.File(path, 'x') as dest:
        dest.attrs.update(synthetic_source=sweep.metadata['synthetic_source'], sweep_id=sweep.sweep_id,
                          label=label, source=source,
                          validation_status='synthetic_reference', first_valid_row=sweep.geometry.first_row,
                          threshold=0.5)
        dest['frame_id'] = sweep.ids
        dest['frame_time_s'] = sweep.times
        probs = dest.create_dataset('probability', (len(sweep.ids), *sweep.geometry.shape), dtype='u1',
                                    chunks=(1, *sweep.geometry.shape), compression='lzf')
        for index, matrix in enumerate(pixel_matrices):
            xyz = pixel_positions(matrix, sweep.geometry.active_shape)
            coords = np.moveaxis(xyz, -1, 0)
            probs[index, sweep.geometry.first_row:] = structures(*coords)[label] if sample is None else sample(*coords)


def matching_probability(source, source_key, source_id, sweep_id, image_shape, first_row):
    meta = source.attrs
    if not source_id or source_id != meta.get(source_key) or sweep_id != meta['sweep_id']:
        raise ValueError('逐帧概率与 B-mode 的来源文件或 sweep 不匹配')
    pixels = source['probability']
    if tuple(pixels.shape[1:]) != tuple(image_shape) or meta['first_valid_row'] != first_row:
        raise ValueError('概率图必须对应原始 B-mode 的行列与有效区域')
    return pixels


def fuse_predictions(run, predictions, out, branch='A', smooth_iterations=0, reduction=0., *, local_preview=False):
    manifest = read_json(run / 'manifest.json')
    is_preview = manifest['status'] == 'uncalibrated_local_preview'
    if local_preview != is_preview or branch not in manifest.get('branches', []):
        kind = '局部预览' if local_preview else '已标定重建'
        raise ValueError(f'需要已完成的{kind} {branch} 分支，当前状态为 {manifest["status"]}')
    matrix_field = 'T_local_from_cropped_pixel' if local_preview else 'T_W_from_cropped_pixel'
    shared = manifest['grid']
    grid = Grid(np.asarray(shared['origin_xyz_mm']), tuple(shared['size_xyz']), shared['spacing_xyz_mm'][0])
    coverage = sitk.GetArrayFromImage(sitk.ReadImage(str(run / f'coverage_{branch}.mha'))) != 0
    with np.load(run / 'frame_transforms.npz') as transforms, h5py.File(predictions, 'r') as source:
        meta = source.attrs
        label = str(meta['label'])
        if label not in LABELS:
            raise ValueError(f'组织 {label} 没有对应的交付标签')
        if 'synthetic_source' in manifest:
            source_key = 'synthetic_source'
            original = manifest[source_key]
        else:
            source_key = 'source_sha256'
            original = manifest.get(source_key) or manifest['local_sha256']
        first = manifest['first_valid_row']
        pixels = matching_probability(source, source_key, original, manifest['sweep_id'], manifest['image_shape_vu'], first)
        ids = transforms['frame_id']
        used = set(manifest['used_frames'])
        lookup = {int(fid): i for i, fid in enumerate(source['frame_id'][:])}
        row_by_id = {int(fid): i for i, fid in enumerate(ids)}
        processing_order = manifest.get('processing_order_frame_ids', manifest['used_frames'])
        matched = [(row_by_id[fid], lookup[fid]) for fid in processing_order if fid in used and fid in lookup]
        if not matched:
            raise ValueError('该预测文件与本次融合使用的帧没有交集')
        matrices = transforms[matrix_field]
        images = ((i, pixels[k, first:, :]) for i, k in matched)
        method = manifest.get('branch_fusion', {}).get(branch, manifest['fusion'])
        if method in ('kernel', 'adaptive'):
            # 重放灰度生成的半径和全部帧的密度状态，缺标签的帧仍推进观测历史。
            state = VolumeAccumulator(grid, method, KernelConfig(**manifest['kernel_config']))
            empty_image = np.zeros(pixels.shape[1:])[first:]
            with h5py.File(run / manifest['kernel_features'], 'r') as features:
                for fid in processing_order:
                    row = row_by_id[fid]
                    group = features[str(row)]
                    radii = (float(group.attrs['normal_radius_mm']), group['in_plane_radius_mm'][()])
                    image = pixels[lookup[fid], first:, :] if fid in lookup else empty_image
                    state.update(image, matrices[row], radii=radii, accumulate=fid in lookup)
            probability, weight, _ = state.result()
        else:
            probability, weight, _ = compound(images, matrices, grid, method)
        threshold = float(meta['threshold'])
        model_source = str(meta['source'])
        validation = str(meta['validation_status'])
        provenance = {k: str(meta[k]) for k in ('model_revision', 'weights_sha256', 'weights_license') if k in meta}
    observed = coverage & (weight > 0)
    probability[~observed] = 0
    foreground = (probability >= threshold) & observed
    out.mkdir(parents=True, exist_ok=False)
    label_coverage = out / 'label_coverage.mha'
    grid.write(out / 'probability.mha', probability)
    grid.write(out / 'probability_weight.mha', weight)
    grid.write(label_coverage, observed.astype(np.uint8))
    export_masks(run, {label: foreground}, model_source, out / 'structures', branch,
                 smooth_iterations, reduction, coverage_path=label_coverage, validation_status=validation,
                 coordinate_frame=manifest.get('coordinate_frame', 'W'))
    report = dict(label=label, branch=branch, source=model_source, validation_status=validation,
                  predictions=str(predictions.resolve()), reconstruction=str(run.resolve()), **provenance,
                  used_frame_ids=[int(ids[i]) for i, _ in matched], grayscale_fused_frames=len(used),
                  compounding='shared per-frame probability mean on the reconstruction grid', interpolation=method,
                  threshold=threshold, coverage='intersection of probability contributions and branch observation',
                  observed_voxels=int(observed.sum()), grid=shared, structures='structures/structures.json')
    if local_preview:
        report['coordinate_frame'] = manifest['coordinate_frame']
    if manifest['kind'] == 'analytic phantom' and label in ('thyroid', 'nodule'):
        truth = sitk.GetArrayFromImage(sitk.ReadImage(str(run / f'structures_{branch}' / f'{label}.mha')))
        metrics = mask_metrics(foreground, observed & (truth != 0), grid.spacing)
        report['analytic_reference'] = dict(source='analytic voxel centers within observed label coverage', **metrics)
    target = manifest.get('ct_target')
    if target and label == target['label']:
        truth = sitk.GetArrayFromImage(sitk.ReadImage(str(run / target['reference']))) != 0
        supported = truth & observed
        count, seen = int(truth.sum()), int(supported.sum())
        full = mask_metrics(foreground, truth, grid.spacing)
        report['ct_reference'] = dict(
            source='same CT mask resampled on the reconstruction grid', sha256=target['sha256'],
            reference_voxels=count, observed_reference_voxels=seen,
            reference_coverage=seen / count if count else None,
            full_grid=full, observed=full if seen == count else mask_metrics(foreground, supported, grid.spacing))
    write_json(out / 'fusion.json', report)
    print(f'{out} | {len(matched)} probability frames | {int(observed.sum())} observed voxels')
