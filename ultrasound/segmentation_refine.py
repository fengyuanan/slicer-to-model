"""Image-guided research candidates on the original grids. Inputs are frozen masks."""
import numpy as np
from scipy import ndimage as ndi


def _boundary_field(gray, mask, spacing):
    # Use a coarse physical grid for derivatives, with each block centred at its mean.
    step = np.maximum(1, np.rint(.45 / spacing).astype(int))
    shape = np.array(mask.shape) // step
    crop = tuple(slice(0, n) for n in shape * step)
    blocks = tuple(np.column_stack((shape, step)).ravel())

    def average(volume):
        return volume[crop].reshape(blocks).mean(axis=(1, 3, 5), dtype=np.float32)

    pitch = spacing * step
    level = ndi.gaussian_filter(average(mask), .7 / pitch)
    image = ndi.gaussian_filter(average(gray), .6 / pitch)
    normals = np.gradient(level, *pitch)
    norm = np.sqrt(sum(x*x for x in normals)).clip(min=.03)
    for axis in normals:
        axis /= norm

    # Positive gradient toward gland tissue. Follow the local contrast peak either way.
    contrast = sum(a*b for a, b in zip(normals, np.gradient(image, *pitch)))
    support = ndi.gaussian_filter(np.maximum(contrast, 0), 1.0 / pitch)
    slope = sum(a*b for a, b in zip(normals, np.gradient(support, *pitch)))
    # Dampen weak edges. Only the offset is resampled, never the coarse mask.
    shift = -.03 * ndi.gaussian_filter(slope, .8 / pitch)
    confidence = np.minimum(1., support / 6.)
    return np.clip(shift, -.35, .35) * confidence, step


def refine_gland(image, extended, spacing_xyz):
    """Return a boolean ZYX candidate for a single lobe, with unchanged slice areas.

    image is the native uint8 B-mode volume. Both inputs must share its physical grid.
    """
    spacing = np.asarray(spacing_xyz, dtype=float)
    if image.ndim != 3 or image.shape != extended.shape or image.dtype != np.uint8:
        raise ValueError('Expected aligned ZYX uint8 image and mask')
    if spacing.shape != (3,) or not np.isfinite(spacing).all() or np.any(spacing <= 0):
        raise ValueError('Expected positive finite XYZ spacing in mm')
    spacing = spacing[::-1]
    result = extended.astype(bool)
    area = np.count_nonzero(result, axis=(1, 2))
    if not area.any():
        return result
    # Limit all floating point work to the predicted lobe and a margin for filtering.
    roi = []
    for axis, mm in enumerate(spacing):
        occupied = np.flatnonzero(result.any(axis=tuple(i for i in range(3) if i != axis)))
        pad = int(np.ceil(4 / mm))
        roi.append(slice(max(0, occupied[0] - pad), occupied[-1] + pad + 1))
    roi = tuple(roi)
    local = result[roi]
    gray = image[roi]
    if np.any(np.array(local.shape) < 2 * np.maximum(1, np.rint(.45 / spacing))) or not np.ptp(gray):
        return result

    field, step = _boundary_field(gray, local, spacing)
    y, x = np.indices(local.shape[1:], dtype=np.float32)
    coords = np.array([np.zeros_like(y), (y+.5)/step[1]-.5, (x+.5)/step[2]-.5], dtype='f')
    # Preserve the extended poles and disjoint or small sections. On body sections
    # transfer exactly as many pixels into supported tissue as we remove elsewhere.
    body_min = max(.35 * area.max(), np.pi / spacing[1:].prod())
    for z, count in enumerate(area[roi[0]]):
        if count < body_min:
            continue
        original = local[z]
        if ndi.label(original)[1] != 1:
            continue
        coords[0].fill((z+.5)/step[0]-.5)
        offset = ndi.map_coordinates(field, coords, order=1, mode='nearest')
        level = ndi.gaussian_filter(original.astype('f'), .45 / spacing[1:])
        # Keep weakly supported pixels on their original side of the boundary.
        score = np.where(original, np.maximum(level, .5), np.minimum(level, .5)) + offset
        swaps = min(np.count_nonzero(original & (score < .5)),
                    np.count_nonzero(~original & (score > .5)))
        if not swaps:
            continue
        low = np.partition(score[original], swaps - 1)[swaps - 1]
        high = np.partition(score[~original], -swaps)[-swaps]
        candidate = (original & (score > low)) | (~original & (score >= high))
        if candidate.sum() != count or ndi.label(candidate)[1] != 1:
            continue
        if np.any(candidate & original):
            local[z] = candidate
    return result


def refine_nodule(image, frozen, pixels_per_mm):
    """Refine one oversized TN3K focus with a dark rim. Return mask and audit details.

    Operates on a single uint8 YX crop, without caliper coordinates or outlines.
    Preserve other components, tiny targets and ambiguous rims.
    """
    if image.ndim != 2 or image.shape != frozen.shape or image.dtype != np.uint8:
        raise ValueError('Expected aligned YX uint8 image and mask')
    if not np.isfinite(pixels_per_mm) or pixels_per_mm <= 0:
        raise ValueError('Invalid pixel scale')
    result = frozen.astype(bool)
    labels, count = ndi.label(result)
    if not count:
        return result, dict(status='empty')
    target = labels == np.argmax(np.bincount(labels.ravel())[1:]) + 1
    radius = np.sqrt(target.sum() / np.pi)
    if radius < 2 * pixels_per_mm or radius < 8:
        return result, dict(status='small')
    # Search for a dark annulus, brighter on both sides, within the frozen prediction.
    step = max(1, round(.12 * pixels_per_mm))
    interior = ndi.distance_transform_edt(target) > .25 * radius
    points = np.argwhere(interior[::step, ::step]) * step
    if not len(points):
        return result, dict(status='thin')
    angle = np.arange(48) * (2 * np.pi / 48)
    rays = np.array([np.sin(angle), np.cos(angle)])
    gray = ndi.gaussian_filter(image.astype('f'), .15 * pixels_per_mm)

    def sample(centers, distance):
        coords = centers.T[:, :, None] + rays[:, None, :] * distance
        return ndi.map_coordinates(gray, coords, order=1, mode='nearest')

    best = 0.
    support = 0.
    for r in np.arange(.25 * radius, .75 * radius, step):
        inside = sample(points, .60 * r)
        ring = sample(points, r)
        outside = sample(points, 1.30 * r)
        contrast = np.minimum(inside, outside) - ring
        strength = contrast.mean(axis=1)
        i = strength.argmax()
        if strength[i] > best:
            best = float(strength[i])
            center = points[i]
            peak = r
            support = float(np.mean(contrast[i] > 0))
    if support < .75 or best < .25 * gray[target].std():
        return result, dict(status='weak_rim', contrast=best)

    # Track the trough along each ray. Retain the outer half of the search margin.
    samples = np.linspace(.85, 1.15, 13) * peak
    profile = sample(center[None], samples[:, None])
    radii = samples[profile.argmin(axis=0)] + .15 * peak
    radii = ndi.gaussian_filter1d(radii, 2., mode='wrap')
    y, x = np.nonzero(target)
    dy, dx = y - center[0], x - center[1]
    limit = np.interp(np.arctan2(dy, dx), angle, radii, period=2*np.pi)
    result[y, x] = np.hypot(dy, dx) <= limit
    if ndi.label(result)[1] != count:
        return frozen.astype(bool), dict(status='split')
    return result, dict(status='rim', center_yx=center.tolist(), radius_px=float(peak),
                        contrast=best, angular_support=support)


def estimate_focus(longitudinal, transverse, pixels_per_mm, center_xyz, origin_xyz, step_mm, shape_zyx):
    """P082 display estimate using two YX silhouettes and a fixed display center.

    As in the original display, assume perpendicular sections and taper the
    transverse shape along the longitudinal silhouette. No gland clipping.
    """
    if longitudinal.ndim != 2 or transverse.ndim != 2 or longitudinal.shape != transverse.shape:
        raise ValueError('Expected two YX masks on the same crop')
    if not np.isfinite([pixels_per_mm, step_mm]).all() or min(pixels_per_mm, step_mm) <= 0:
        raise ValueError('Invalid image or display scale')
    if any(ndi.label(m)[1] != 1 for m in (longitudinal, transverse)):
        raise ValueError('A single connected focus is required in each view')
    cols = np.flatnonzero(longitudinal.any(axis=0))
    top = longitudinal[:, cols].argmax(axis=0) - .5
    bottom = len(longitudinal) - longitudinal[::-1, cols].argmax(axis=0) - .5
    span = bottom - top
    mid = (bottom + top) / 2
    v, u = np.where(transverse)
    cx, cy = (u.min()+u.max())/2, (v.min()+v.max())/2
    sdf = ndi.distance_transform_edt(transverse) - ndi.distance_transform_edt(~transverse.astype(bool))
    x, y, z = [(o + np.arange(n) * step_mm - c) * pixels_per_mm
               for o, n, c in zip(origin_xyz, shape_zyx[::-1], center_xyz)]
    # In the display frame positive X points left, Y up, and Z toward smaller columns.
    col_z = (cols[0]+cols[-1])/2 - z
    result = np.zeros(shape_zyx, dtype=bool)
    xx, yy = np.meshgrid(x, y)
    for iz in np.flatnonzero((col_z >= cols[0]-.5) & (col_z <= cols[-1]+.5)):
        width = np.interp(col_z[iz], cols, span)
        offset = np.interp(col_z[iz], cols, mid) - mid[span.argmax()]
        source_x = cx - xx * span.max() / width
        source_y = cy - (yy + offset) * (np.ptp(v)+1) / width
        result[iz] = ndi.map_coordinates(sdf, [source_y, source_x], order=1, cval=-1) > 0
    return result
