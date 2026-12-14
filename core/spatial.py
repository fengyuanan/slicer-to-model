from itertools import product

import numpy as np


def image_affine(image):
    affine = np.eye(4)
    affine[:3, :3] = np.asarray(image.GetDirection()).reshape(3, 3) * image.GetSpacing()
    affine[:3, 3] = image.GetOrigin()
    return affine


def world_points(indices_zyx, affine):
    return indices_zyx[..., ::-1] @ affine[:3, :3].T + affine[:3, 3]


def _extent(projections):
    occupied = [np.flatnonzero(axis) for axis in projections]
    return np.array([i[0] for i in occupied]), np.array([i[-1] + 1 for i in occupied])


def bounds(mask):
    # 非空掩膜的 ZYX 索引范围，右端不含在内。
    return _extent(mask.any(axis=axes) for axes in ((1, 2), (0, 2), (0, 1)))


def physical_box(lo, hi, affine):
    # 索引落在体素中心；旋转后要用全部八个边角求物理包围盒。
    corners = np.array(list(product(*zip(lo - .5, hi - .5))))
    xyz = world_points(corners, affine)
    return np.array([xyz.min(axis=0), xyz.max(axis=0)])


def mask_geometry(mask, affine):
    # 按轴统计前景数，避免为每个前景体素分配一行三维坐标。
    counts = [np.count_nonzero(mask, axis=axes) for axes in ((1, 2), (0, 2), (0, 1))]
    count = int(counts[0].sum())
    if not count:
        return 0, None, None
    center = np.array([np.arange(len(n)) @ n for n in counts]) / count
    return count, world_points(center, affine), physical_box(*_extent(counts), affine)
