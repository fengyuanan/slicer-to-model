"""将逐帧组织概率投至已有重建的物理网格，再提取可观察的组织表面。"""
from itertools import product

import h5py
import numpy as np
import SimpleITK as sitk

from core.io import digest, write_image, write_json
from core.spatial import image_affine
from .segmentation import LABELS, _relative_path, export_masks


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
    T_W_from_cropped_pixel。local 坐标显式传 coordinate_frame='local'，并使用
    T_local_from_cropped_pixel。每份 HDF5 沿用单类单扫查属性与 frame_id/probability。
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
    matrix_field = 'T_local_from_cropped_pixel' if coordinate_frame == 'local' else 'T_W_from_cropped_pixel'
    for record in frame_records:
        key = frame_key(record)
        if key in records:
            raise ValueError(f'重建帧联合标识重复 {key}')
        matrix = np.asarray(record[matrix_field])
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
                                     used=[], seen=set(), skipped=[], inputs=[], matched=0, unmatched=[])
            state = labels[label]
            if threshold != state['threshold']:
                raise ValueError(f'{label} 的概率阈值不一致')
            state['inputs'].append(dict(path=_relative_path(path, output), sha256=digest(path), source=str(meta['source']),
                                       validation_status=str(meta['validation_status']),
                                       **{k: str(meta[k]) for k in ('model_revision', 'weights_sha256', 'weights_license',
                                                                  'reviewer', 'version', 'selection_sha256',
                                                                  'prediction_sha256')
                                          if k in meta}))
            ids, pixels = source['frame_id'][:], source['probability']
            if len(ids) != len(pixels) or ('label_state' in source and len(source['label_state']) != len(ids)):
                raise ValueError('帧号、概率与标签状态的行数须相同')
            for row, fid in enumerate(ids):
                key = frame_key(meta, fid)
                if key in state['seen']:
                    raise ValueError(f'{label} 标签联合标识重复 {key}')
                state['seen'].add(key)
                source_field = 'source_sha256' if meta.get('source_sha256') else 'synthetic_source'
                frame_source = {source_field: key[0], 'sweep_id': key[1], 'frame_id': key[2]}
                if key not in records:
                    state['unmatched'].append(frame_source)
                    continue
                state['matched'] += 1
                record = records[key]
                label_state = source['label_state'].asstr()[row] if 'label_state' in source else 'labeled'
                if label_state not in ('labeled', 'reviewed_empty', 'missing', 'unreviewed', 'low_confidence'):
                    raise ValueError(f'未知标签状态 {label_state}')
                provenance = dict(frame_source, label_state=label_state)
                if 'candidate_seen' in source:
                    provenance['candidate_seen'] = bool(source['candidate_seen'][row])
                if 'instance_id' in source:
                    provenance['instance_id'] = source['instance_id'].asstr()[row] or None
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
                _accumulate_probability(image, np.asarray(record[matrix_field]),
                                        inverse_affine, state['total'], state['weight'])
                state['used'].append(provenance)
    if not labels:
        raise ValueError('至少需要一份逐类概率输入')
    output.mkdir(parents=True, exist_ok=False)
    masks, coverage_paths, probability_paths, weight_paths = {}, {}, {}, {}
    sources, validations, reports, provenance = {}, {}, {}, {}
    for label, state in labels.items():
        weight = state['weight']
        observed = coverage & (weight > 0)
        probability = np.divide(state['total'], weight, out=np.zeros_like(weight), where=observed)
        masks[label] = observed & (probability >= state['threshold'])
        coverage_paths[label] = output/f'{label}_coverage.mha'
        probability_paths[label] = output/f'{label}_probability.mha'
        write_image(coverage_paths[label], observed.astype(np.uint8), reference)
        write_image(probability_paths[label], probability.astype(np.float32), reference)
        weight_paths[label] = output/f'{label}_weight.mha'
        write_image(weight_paths[label], weight.astype(np.float32), reference)
        sources[label] = '; '.join(dict.fromkeys(item['source'] for item in state['inputs']))
        validations[label] = '; '.join(dict.fromkeys(item['validation_status'] for item in state['inputs']))
        used_keys = {frame_key(row) for row in state['used']}
        reports[label] = dict(inputs=state['inputs'], used_frames=state['used'], skipped_frames=state['skipped'],
                             source_matched_frames=state['matched'], unmatched_frames=state['unmatched'],
                             absent_or_skipped_frames=len(records) - len(used_keys),
                             observed_voxels=int(observed.sum()), foreground_voxels=int(masks[label].sum()),
                             threshold=state['threshold'], probability=probability_paths[label].name,
                             coverage=coverage_paths[label].name, weight=f'{label}_weight.mha')
        report = reports[label]
        report['status'] = 'exported' if masks[label].any() else 'empty_in_coverage'
        report['label_status'] = 'supported'
        if not observed.any():
            report['status'] = 'unobserved'
            report['label_status'] = 'outside_coverage' if state['used'] else 'missing_labels'
        if not state['matched']:
            report.update(status='no_source_match', label_status='no_source_match')
        report['provenance'] = f'structures/{label}_source.json'
        provenance[label] = {key: value for key, value in report.items() if key != 'provenance'}
        provenance[label]['inputs'] = [dict(item, path=_relative_path(output/item['path'], output/'structures'))
                                      for item in state['inputs']]
    structures = export_masks(run, masks, sources, output/'structures', branch=branch, reduction=reduction,
                              coverage_path=coverage_path, coverage_paths=coverage_paths,
                              probability_paths=probability_paths, validation_status=validations,
                              coordinate_frame=coordinate_frame, weight_paths=weight_paths, provenance=provenance)
    write_json(output/'fusion.json', dict(reconstruction=_relative_path(run, output), branch=branch,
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
