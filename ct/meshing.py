import numpy as np
from scipy import ndimage

from core.mesh import field_mesh
from core.sdf import resample_sdf, signed_distance
from core.spatial import bounds, world_points
from .segmentation import ras_affine


def cropped_sdf(mask, image, padding):
    lo, hi = bounds(mask)
    start = np.maximum(lo - padding, 0)
    stop = np.minimum(hi + padding, mask.shape)
    crop = tuple(slice(a, b) for a, b in zip(start, stop))
    affine = ras_affine(image)
    affine[:3, 3] = world_points(start, affine)
    truncated = bool(np.any(lo == 0) or np.any(hi == mask.shape))
    return signed_distance(mask[crop], image.GetSpacing()[::-1]), affine, truncated


def smooth_mesh_pair(mask, image, sigma_mm, interp_spacing_mm=0.0, *, include_before=True):
    if not mask.any() or mask.all():
        raise ValueError("掩膜需要同时包含前景和背景才能提取表面。")
    native_sigma = sigma_mm / np.asarray(image.GetSpacing()[::-1])
    # 高斯核之外保留一层原生采样，供线性插值和跨零点取面使用。
    field, affine, truncated = cropped_sdf(mask, image, np.ceil(4 * native_sigma).astype(int) + 1)
    before = field_mesh(field, field < 0, affine) if include_before else None
    if interp_spacing_mm > 0:
        field, affine = resample_sdf(field, affine, interp_spacing_mm)
    if sigma_mm > 0:
        spacing_zyx = np.linalg.norm(affine[:3, :3], axis=0)[::-1]
        field = ndimage.gaussian_filter(field, sigma_mm / spacing_zyx, mode="nearest")
    if not field.min() < 0 < field.max():
        raise ValueError("处理后的距离场无法提取零等值面。请减小 --smooth-sigma-mm 或 --interp-spacing-mm。")
    # 零值恰好落在体素中心时，裁剪也要在其外侧留一层正值采样。
    after = field_mesh(field, field <= 0, affine)
    return before, after, truncated
