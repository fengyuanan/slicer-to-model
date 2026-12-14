from itertools import product

import numpy as np
from scipy import ndimage


def signed_distance(mask, spacing_zyx):
    if not mask.any() or mask.all():
        return None
    field = ndimage.distance_transform_edt(~mask, sampling=spacing_zyx)
    field -= ndimage.distance_transform_edt(mask, sampling=spacing_zyx)
    return field.astype(np.float32)


def resample_sdf(field, affine, target_spacing_mm):
    spacing_zyx = np.linalg.norm(affine[:3, :3], axis=0)[::-1]
    intervals = np.asarray(field.shape) - 1
    dense_intervals = np.maximum(intervals, np.ceil(intervals * spacing_zyx / target_spacing_mm).astype(int))
    if np.array_equal(intervals, dense_intervals):
        return field, affine

    # 将首尾体素中心固定在原网格上，只增采样。实际步长至多为目标步长。
    scale_zyx = intervals / dense_intervals
    dense = ndimage.affine_transform(field, np.diag(scale_zyx), output_shape=tuple(dense_intervals + 1),
                                     order=1, mode="nearest", prefilter=False)
    dense_affine = affine.copy()
    dense_affine[:3, :3] *= scale_zyx[::-1]
    return dense, dense_affine


def query_sdf(points_world, field, affine, *, truncated=False):
    points = np.asarray(points_world, dtype=float)
    flat = points.reshape(-1, 3)
    inverse = np.linalg.inv(affine)
    zyx = (flat @ inverse[:3, :3].T + inverse[:3, 3])[:, ::-1]
    last = np.asarray(field.shape) - 1
    valid = ((zyx >= -1e-7) & (zyx <= last + 1e-7)).all(axis=1)
    indices = np.clip(zyx[valid], 0, last)
    distances = np.full(len(flat), np.nan)
    if len(indices):
        values = ndimage.map_coordinates(field, indices.T, order=1, prefilter=False)
        if truncated:
            spacing = np.linalg.norm(affine[:3, :3], axis=0)[::-1]
            # 只有插值所用体素的最近异类距离都小于视野边距，才返回可用距离。
            lower, upper = np.floor(indices).astype(int), np.ceil(indices).astype(int)
            known = np.ones(len(indices), dtype=bool)
            for combo in product((False, True), repeat=3):
                corner = np.where(combo, upper, lower)
                edge = np.min(np.minimum(corner + .5, last - corner + .5) * spacing, axis=1)
                known &= np.abs(field[tuple(corner.T)]) < edge
            values[~known] = np.nan
        distances[valid] = values
    return distances.reshape(points.shape[:-1]), np.isfinite(distances).reshape(points.shape[:-1])
