import numpy as np
from scipy import ndimage


def mask_surface_distances(predicted, reference, voxel_mm):
    surface_b = predicted & ~ndimage.binary_erosion(predicted)
    surface_s = reference & ~ndimage.binary_erosion(reference)
    bs = ndimage.distance_transform_edt(~surface_s, sampling=voxel_mm)[surface_b]
    sb = ndimage.distance_transform_edt(~surface_b, sampling=voxel_mm)[surface_s]
    return {"assd_mm": float((bs.mean() + sb.mean()) / 2),
            "hd95_mm": float(max(np.percentile(bs, 95), np.percentile(sb, 95)))}


def volume_metrics(n, m, intersection, voxel_volume):
    n, m, intersection = int(n), int(m), int(intersection)
    union = n + m - intersection
    return {
        "dice": 2 * intersection / (n + m) if n + m else None,
        "iou": intersection / union if union else None,
        "overlap_rate": intersection / m if m else None,
        "precision": intersection / n if n else None,
        "volume_model_mm3": n * voxel_volume,
        "volume_reference_mm3": m * voxel_volume,
        "intersection_volume_mm3": intersection * voxel_volume,
        "volume_diff_fraction": (n - m) / m if m else None,
    }


def mask_metrics(predicted, reference, spacing):
    """同一等距三维网格上的二值掩膜；由调用者选择评价区域。"""
    n, m = np.count_nonzero(predicted), np.count_nonzero(reference)
    scores = volume_metrics(n, m, np.count_nonzero(predicted & reference), spacing ** 3)
    if n and m:
        scores.update(mask_surface_distances(predicted, reference, spacing))
        offset = np.subtract(ndimage.center_of_mass(predicted), ndimage.center_of_mass(reference))
        scores['centroid_error_mm'] = float(np.linalg.norm(offset) * spacing)
    return scores
