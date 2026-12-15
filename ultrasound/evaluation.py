import h5py
import numpy as np
from PIL import Image, ImageDraw
from pathlib import Path
from tempfile import TemporaryDirectory

from core.io import read_json, write_json
from core.metrics import mask_surface_distances
from .geometry import calibrated_poses


def annotation_rows(reference):
    rows = reference['frames']
    if len({row['frame_id'] for row in rows}) != len(rows):
        raise ValueError('标注帧号须唯一')
    usable = []
    for row in rows:
        state = row.get('label_state', 'labeled')
        if state in ('missing', 'unreviewed', 'low_confidence'):
            continue
        if state not in ('labeled', 'reviewed_empty'):
            raise ValueError(f'未知标签状态 {state}')
        usable.append(row)
    if not usable:
        raise ValueError('没有已标注或已复核为空的帧')
    return usable


def annotation_mask(root, item, shape):
    if item.get('polygons'):
        if item.get('mask') or item.get('label_state') == 'reviewed_empty':
            raise ValueError('轮廓不能同时指定 PNG 或已复核为空')
        height, width = shape
        layer = Image.new('L', (width, height))
        draw = ImageDraw.Draw(layer)
        for polygon in item['polygons']:
            xy = np.asarray(polygon)
            if (xy.ndim != 2 or xy.shape[1] != 2 or len(xy) < 3 or xy.dtype.kind not in 'iu'
                    or (xy < 0).any() or (xy >= [width, height]).any()):
                raise ValueError('轮廓需要至少三个原图范围内的整数像素坐标')
            draw.polygon(xy.ravel().tolist(), fill=1)
        return np.asarray(layer) != 0
    if item.get('label_state') == 'reviewed_empty' and not item.get('mask'):
        return np.zeros(shape, dtype=bool)
    if not item.get('mask'):
        raise ValueError(f'帧 {item["frame_id"]} 缺少二值 PNG')
    with Image.open(root / item['mask']) as image:
        mask = np.asarray(image)
    if mask.shape != shape or not np.isin(mask, [0, 1, 255]).all():
        raise ValueError(f'帧 {item["frame_id"]} 需要原图尺寸的单通道二值 PNG')
    if item.get('label_state') == 'reviewed_empty' and mask.any():
        raise ValueError('已复核为空的掩膜不能包含前景')
    return mask != 0


def import_annotations(template, references, output):
    """将有来源的原图二值 PNG 转成融合输入，只保存已标注帧。"""
    from .segmentation import LABELS

    reference = read_json(references)
    if not reference.get('source') or not reference.get('frames') or reference.get('label') not in LABELS:
        raise ValueError('标注需要来源 source、有效 label 和非空 frames')
    frames = [r for r in annotation_rows(reference) if r.get('split', 'candidate') == 'candidate']
    if not frames:
        raise ValueError('留出帧、位姿无效帧和外部截图只作二维复核，无可融合标注')
    ids = [item['frame_id'] for item in frames]
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(template, 'r') as source, TemporaryDirectory(dir=output.parent) as temp:
        if source.attrs.get('scope') == 'external_2d_only':
            raise ValueError('外部截图没有标定位姿，只作二维复核')
        key = 'synthetic_source' if 'synthetic_source' in source.attrs else 'source_sha256'
        for field in (key, 'sweep_id', 'first_valid_row'):
            if reference.get(field) != source.attrs[field]:
                raise ValueError(f'标注与模板的 {field} 不一致')
        lookup = {int(fid): i for i, fid in enumerate(source['frame_id'][:])}
        shape = source['probability'].shape[1:]
        staged = Path(temp) / 'annotations.h5'
        with h5py.File(staged, 'w') as dest:
            dest.attrs.update({field: source.attrs[field] for field in (key, 'sweep_id', 'first_valid_row')})
            dest.attrs.update(label=reference['label'], source=reference['source'], threshold=.5,
                              validation_status=reference.get('validation_status', 'supplied_annotation_unreviewed'),
                              annotation_manifest=str(references.resolve()))
            for field in ('reviewer', 'version', 'selection_sha256', 'prediction_sha256'):
                if field in reference:
                    dest.attrs[field] = reference[field]
            dest['candidate_seen'] = [bool(item.get('candidate_seen')) for item in frames]
            dest['instance_id'] = np.asarray([str(item.get('instance_id') or '') for item in frames],
                                             dtype=h5py.string_dtype())
            dest['frame_id'] = ids
            dest['label_state'] = np.array([item.get('label_state', 'labeled') for item in frames],
                                           dtype=h5py.string_dtype())
            probabilities = dest.create_dataset('probability', (len(ids), *shape), dtype='u1',
                                                chunks=(1, *shape), compression='lzf')
            for row, item in enumerate(frames):
                if item['frame_id'] not in lookup:
                    raise ValueError(f'模板缺少帧 {item["frame_id"]}')
                probabilities[row] = annotation_mask(references.parent, item, shape).astype(np.uint8)
            if 'frame_time_s' in source:
                dest['frame_time_s'] = [source['frame_time_s'][lookup[fid]] for fid in ids]
        staged.replace(output)
    return output


def evaluate_predictions(predictions, references, out):
    reference = read_json(references)
    if not reference.get('source') or not reference['frames']:
        raise ValueError('参考标注需要来源 source 和非空 frames 列表')
    rows = []
    with h5py.File(predictions, 'r') as source:
        key = 'synthetic_source' if 'synthetic_source' in source.attrs else 'source_sha256'
        for name in (key, 'sweep_id', 'first_valid_row', 'label'):
            if reference.get(name) != source.attrs[name]:
                raise ValueError(f'参考标注与预测的 {name} 不一致')
        frame_ids = source['frame_id'][:]
        lookup = {int(fid): i for i, fid in enumerate(frame_ids)}
        frames = annotation_rows(reference)
        if 'evaluation_frame_id' in source:
            # 截图的测量标记或光标可能泄露目标位置。资格以输入清单为准。
            eligible = set(source['evaluation_frame_id'][:])
            frames = [row for row in frames if row['frame_id'] in eligible]
            if not frames:
                raise ValueError('没有可独立评价的无叠加灰阶截图')
        if any(item.get('candidate_seen') for item in frames):
            raise ValueError('已查看模型候选的复核记录不能作为独立评价参考')
        if len(lookup) != len(frame_ids):
            raise ValueError('帧号须唯一，避免重复评价或覆盖原始帧')
        first = int(source.attrs['first_valid_row'])
        threshold = float(source.attrs['threshold'])
        for item in frames:
            fid = item['frame_id']
            if fid not in lookup:
                raise ValueError(f'预测缺少参考帧 {fid}')
            probability = source['probability'][lookup[fid]]
            actual = annotation_mask(references.parent, item, probability.shape)[first:]
            predicted = probability[first:] >= threshold
            tp = int((actual & predicted).sum())
            fp = int((~actual & predicted).sum())
            fn = int((actual & ~predicted).sum())
            row = dict(frame_id=fid, true_positive_pixels=tp, false_positive_pixels=fp,
                       false_negative_pixels=fn, reference_foreground_pixels=int(actual.sum()),
                       predicted_foreground_pixels=int(predicted.sum()),
                       dice=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,
                       iou=tp/(tp+fp+fn) if tp+fp+fn else None)
            if 'pixel_spacing_vu_mm' in reference and predicted.any() and actual.any():
                row.update(mask_surface_distances(predicted, actual, reference['pixel_spacing_vu_mm']))
            rows.append(row)
    tp = sum(row['true_positive_pixels'] for row in rows)
    fp = sum(row['false_positive_pixels'] for row in rows)
    fn = sum(row['false_negative_pixels'] for row in rows)
    result = dict(status='evaluated_against_supplied_reference', reference_source=reference['source'],
                  label=reference['label'], sweep_id=reference['sweep_id'], **{key: reference[key]},
                  skipped_frames=len(reference['frames']) - len(frames),
                  evaluation_unit='2D pixels after valid ROI crop', frames=len(rows),
                  dice_micro=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,
                  iou_micro=tp/(tp+fp+fn) if tp+fp+fn else None,
                  precision=tp/(tp+fp) if tp+fp else None, recall=tp/(tp+fn) if tp+fn else None,
                  correctly_empty_frames=sum(row['reference_foreground_pixels'] == row['predicted_foreground_pixels'] == 0
                                             for row in rows),
                  per_frame=rows, threshold=threshold, predictions=str(predictions.resolve()))
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / 'evaluation.json', result)
    return result


def check_calibration(sweep, calibration, references, out):
    reference = read_json(references)
    if not reference.get('source') or not reference['points']:
        raise ValueError('空间参考需要独立来源 source 和非空 points 列表')
    matrices = calibrated_poses(sweep.end_poses, calibration) @ sweep.geometry.image_from_pixel
    lookup = {int(fid): i for i, fid in enumerate(sweep.ids)}
    rows = []
    for item in reference['points']:
        row = lookup[item['frame_id']]
        if sweep.reasons[row] != 'ok':
            raise ValueError(f'参考帧 {item["frame_id"]} 没有有效同步位姿')
        u, v = item['pixel_uv']
        height, width = sweep.geometry.shape
        if not (np.isfinite([u, v]).all() and 0 <= u < width and sweep.geometry.first_row <= v < height):
            raise ValueError('参考像素须位于原图的有效成像区域')
        actual = np.asarray(item['world_xyz_mm'], dtype=float)
        if actual.shape != (3,) or not np.isfinite(actual).all():
            raise ValueError('空间参考点需要三个有限的毫米坐标')
        predicted = (matrices[row] @ [u, v, 0, 1])[:3]
        error = float(np.linalg.norm(predicted-actual))
        rows.append(dict(frame_id=item['frame_id'], predicted_world_xyz_mm=predicted.tolist(),
                         reference_world_xyz_mm=actual.tolist(), error_mm=error))
    errors = np.array([row['error_mm'] for row in rows])
    report = dict(reference_source=reference['source'], calibration_source=calibration['source'],
                  world_frame=calibration.get('world_frame', 'W'), point_count=len(rows),
                  mean_error_mm=float(errors.mean()), rms_error_mm=float(np.sqrt(np.mean(errors**2))),
                  max_error_mm=float(errors.max()), points=rows)
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / 'calibration_check.json', report)
    return report
