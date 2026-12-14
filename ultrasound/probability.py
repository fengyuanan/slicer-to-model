"""将逐帧组织概率投至已有重建的物理网格，再提取可观察的组织表面。"""
from itertools import product

import h5py
import numpy as np
import SimpleITK as sitk

from core.io import digest, read_json, write_image, write_json
from core.metrics import mask_metrics
from core.spatial import image_affine
from .segmentation import LABELS, export_masks


def frame_key(record, frame_id=None):
    """来源哈希（或明确的合成来源）、扫查、原帧号共同标识一帧。"""
    source = record.get('source_sha256') or record.get('synthetic_source')
    if not source:
        raise ValueError('帧标识缺少 source_sha256 或 synthetic_source')
    return str(source), int(record['sweep_id']), int(record['frame_id'] if frame_id is None else frame_id)


def _accumulate_probability(pixels, matrix, inverse_affine, total, weight):
    # 先转入实际 MHA 的体素坐标，再按 LINEAR 权重累计，保留方向和非等距间距。
    transform = inverse_affine @ matrix
    rows, columns = pixels.shape
    positions = (transform[:3, 3] + np.arange(columns)[:, None] * transform[:3, 0]
                 + np.arange(rows)[:, None, None] * transform[:3, 1])
    base = np.floor(positions).astype(np.intp)
    fraction = positions - base
    size = np.asarray(total.shape[::-1])
    for offset in product((0, 1), repeat=3):
        index = base + offset
        weights = np.prod(np.where(offset, fraction, 1 - fraction), axis=-1)
        inside = (weights > 0) & np.all((index >= 0) & (index < size), axis=-1)
        x, y, z = index[inside].T
        np.add.at(total, (z, y, x), pixels[inside] * weights[inside])
        np.add.at(weight, (z, y, x), weights[inside])


def fuse_on_grid(run, predictions, frame_records, output, *, branch='B', coverage_path=None,
                 reduction=0., coordinate_frame='W'):
    """在已有灰度体的实际网格融合多个来源、多个类别的 HDF5 概率。

    frame_records 只传本次输入帧，含联合标识、image_shape_vu、first_valid_row 和
    T_W_from_cropped_pixel。每份 HDF5 沿用单类单扫查属性与 frame_id/probability。
    可选 label_state 为 labeled/reviewed_empty/missing/unreviewed/low_confidence。
    缺行及后三种状态不累计权重，已复核空行以零概率累计其真实权重。
    """
    reference = sitk.ReadImage(str(run/f'volume_{branch}.mha'))
    coverage_path = coverage_path or run/f'coverage_{branch}.mha'
    coverage_image = sitk.ReadImage(str(coverage_path))
    if reference.GetDimension() != 3 or not reference.IsSameImageGeometryAs(coverage_image):
        raise ValueError('灰度体和覆盖图须使用同一三维物理网格')
    coverage = sitk.GetArrayFromImage(coverage_image) != 0
    inverse_affine = np.linalg.inv(image_affine(reference))
    records = {}
    for record in frame_records:
        key = frame_key(record)
        if key in records:
            raise ValueError(f'重建帧联合标识重复 {key}')
        matrix = np.asarray(record['T_W_from_cropped_pixel'])
        if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
            raise ValueError(f'帧 {key} 的物理变换无效')
        records[key] = record
    labels = {}
    for path in predictions:
        with h5py.File(path, 'r') as source:
            meta = source.attrs
            label = str(meta['label'])
            threshold = float(meta['threshold'])
            if label not in LABELS or not np.isfinite(threshold) or not 0 <= threshold <= 1:
                raise ValueError('需要有效组织名及 [0,1] 内的概率阈值')
            if label not in labels:
                labels[label] = dict(total=np.zeros(coverage.shape, np.float64),
                                     weight=np.zeros(coverage.shape, np.float64), threshold=threshold,
                                     used=[], seen=set(), skipped=[], inputs=[])
            state = labels[label]
            if threshold != state['threshold']:
                raise ValueError(f'{label} 的概率阈值不一致')
            state['inputs'].append(dict(path=str(path.resolve()), sha256=digest(path), source=str(meta['source']),
                                       validation_status=str(meta['validation_status']),
                                       **{k: str(meta[k]) for k in ('model_revision', 'weights_sha256', 'weights_license')
                                          if k in meta}))
            ids, pixels = source['frame_id'][:], source['probability']
            if len(ids) != len(pixels) or ('label_state' in source and len(source['label_state']) != len(ids)):
                raise ValueError('帧号、概率与标签状态的行数须相同')
            for row, fid in enumerate(ids):
                key = frame_key(meta, fid)
                if key in state['seen']:
                    raise ValueError(f'{label} 标签联合标识重复 {key}')
                state['seen'].add(key)
                if key not in records:
                    continue
                record = records[key]
                label_state = source['label_state'].asstr()[row] if 'label_state' in source else 'labeled'
                if label_state not in ('labeled', 'reviewed_empty', 'missing', 'unreviewed', 'low_confidence'):
                    raise ValueError(f'未知标签状态 {label_state}')
                source_field = 'source_sha256' if meta.get('source_sha256') else 'synthetic_source'
                provenance = {source_field: key[0], 'sweep_id': key[1], 'frame_id': key[2],
                              'label_state': label_state}
                if label_state in ('missing', 'unreviewed', 'low_confidence'):
                    state['skipped'].append(provenance)
                    continue
                first = int(record['first_valid_row'])
                if (tuple(pixels.shape[1:]) != tuple(record['image_shape_vu'])
                        or int(meta['first_valid_row']) != first or not 0 <= first < pixels.shape[1]):
                    raise ValueError('概率图须对应原始图像的行列与有效区域')
                image = pixels[row, first:, :]
                if not np.isfinite(image).all() or (image < 0).any() or (image > 1).any():
                    raise ValueError('有效标签概率须为 [0,1] 内有限值')
                if label_state == 'reviewed_empty' and image.any():
                    raise ValueError('已复核空标签须为全零概率')
                _accumulate_probability(image, np.asarray(record['T_W_from_cropped_pixel']),
                                        inverse_affine, state['total'], state['weight'])
                state['used'].append(provenance)
    if not labels:
        raise ValueError('至少需要一份逐类概率输入')
    output.mkdir(parents=True, exist_ok=False)
    masks, coverage_paths, probability_paths, sources, validations, reports = {}, {}, {}, {}, {}, {}
    for label, state in labels.items():
        weight = state['weight']
        observed = coverage & (weight > 0)
        probability = np.divide(state['total'], weight, out=np.zeros_like(weight), where=observed)
        masks[label] = observed & (probability >= state['threshold'])
        coverage_paths[label] = output/f'{label}_coverage.mha'
        probability_paths[label] = output/f'{label}_probability.mha'
        write_image(coverage_paths[label], observed.astype(np.uint8), reference)
        write_image(probability_paths[label], probability.astype(np.float32), reference)
        write_image(output/f'{label}_weight.mha', weight.astype(np.float32), reference)
        sources[label] = '; '.join(dict.fromkeys(item['source'] for item in state['inputs']))
        validations[label] = '; '.join(dict.fromkeys(item['validation_status'] for item in state['inputs']))
        used_keys = {frame_key(row) for row in state['used']}
        reports[label] = dict(inputs=state['inputs'], used_frames=state['used'], skipped_frames=state['skipped'],
                             absent_or_skipped_frames=len(records) - len(used_keys),
                             observed_voxels=int(observed.sum()), foreground_voxels=int(masks[label].sum()),
                             threshold=state['threshold'], probability=probability_paths[label].name,
                             coverage=coverage_paths[label].name, weight=f'{label}_weight.mha')
    structures = export_masks(run, masks, sources, output/'structures', branch, reduction=reduction,
                              coverage_path=coverage_path, coverage_paths=coverage_paths,
                              probability_paths=probability_paths, validation_status=validations,
                              coordinate_frame=coordinate_frame)
    write_json(output/'fusion.json', dict(reconstruction=str(run.resolve()), branch=branch,
               coordinate_frame=coordinate_frame, interpolation='LINEAR', compounding='per-class weighted MEAN',
               coverage_kind='intersection of label interpolation support and grayscale interpolation support',
               frame_identity='(source_sha256 or synthetic_source, sweep_id, frame_id)',
               grid=dict(size_xyz=list(reference.GetSize()), origin_xyz_mm=list(reference.GetOrigin()),
                         spacing_xyz_mm=list(reference.GetSpacing()),
                         direction=np.asarray(reference.GetDirection()).reshape(3, 3).tolist(), array_order='zyx'),
               classes=reports, structures='structures/structures.json'))
    return structures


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
    from .reconstruction import Grid, KernelConfig, VolumeAccumulator, compound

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
