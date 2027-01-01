"""Evidence-limited outward compensation of a previous SegThy lobe prediction."""
import numpy as np
from scipy import ndimage as ndi


GRID_MM = .45
MAX_GROWTH_MM = .36
MIN_SUPPORT = 6.


def _edge_support(image, previous, spacing):
    # Block centres form a small physical grid for speckle reduction and normals.
    step = np.maximum(1, np.rint(GRID_MM / spacing).astype(int))
    shape = np.array(image.shape) // step
    crop = tuple(slice(0, n) for n in shape * step)
    blocks = tuple(np.column_stack((shape, step)).ravel())
    pitch = spacing * step

    def average(volume):
        return volume[crop].reshape(blocks).mean(axis=(1, 3, 5), dtype=np.float32)

    gray = ndi.gaussian_filter(average(image), .6 / pitch)
    level = ndi.gaussian_filter(average(previous), 1. / pitch)
    gradient = np.array(np.gradient(level, *pitch))
    strength = np.linalg.norm(gradient, axis=0)
    band = (level > .025) & (level < .85) & (strength > .04)
    points = np.array(np.nonzero(band))
    normal = gradient[:, band] / strength[band]
    offset = normal * (1.2 / pitch[:, None])
    inner = ndi.map_coordinates(gray, points + offset, order=1, mode='nearest')
    outer = ndi.map_coordinates(gray, points - offset, order=1, mode='nearest')

    # Prefer sites still resembling the interior where the drop lies farther out.
    support = np.zeros_like(gray)
    support[band] = gray[band] - outer - np.abs(gray[band] - inner)
    return ndi.gaussian_filter(support, GRID_MM / pitch), step


def _supported_bands(image, previous, spacing, limit):
    # Only a prediction-derived crop needs floating point arrays.
    box = []
    for axis, mm in enumerate(spacing):
        occupied = np.flatnonzero(previous.any(axis=tuple(i for i in range(3) if i != axis)))
        if not occupied.size:
            return
        pad = int(np.ceil(4. / mm))
        box.append(slice(max(0, occupied[0]-pad), occupied[-1]+1+pad))
    box = tuple(box)
    local = previous[box]
    if np.any(np.array(local.shape) < 2 * np.maximum(1, np.rint(GRID_MM / spacing))):
        return
    support, step = _edge_support(image[box], local, spacing)
    # Keep empty sections, small tips and separate components intact.
    for z, section in enumerate(local):
        if section.sum() * spacing[1:].prod() < np.pi:
            continue
        if ndi.label(section)[1] != 1:
            continue
        distance = ndi.distance_transform_edt(~section, sampling=spacing[1:])
        y, x = np.nonzero((distance > 0) & (distance <= limit + 1e-6))
        coords = np.array([np.full_like(y, z), y, x])
        coords = (coords + .5) / step[:, None] - .5
        evidence = ndi.map_coordinates(support, coords, order=1, mode='nearest')
        yield (z + box[0].start, box[1], box[2]), y, x, distance[y, x], evidence


def _grow(section, y, x, allowed):
    # Reachable pixels only. Do not create islands beyond unsupported gaps.
    region = section.copy()
    region[y, x] = allowed
    return ndi.binary_propagation(section, mask=region)


def compensate_gland(image, previous, spacing_xyz):
    """Compensate one lobe on a shared grid. Inputs are native uint8 US and a binary
    §3.6 mask, both ZYX. Return a new boolean array, preserving the original foreground.
    """
    spacing = np.asarray(spacing_xyz, dtype=float)
    if image.ndim != 3 or image.shape != previous.shape or image.dtype != np.uint8:
        raise ValueError('Expected aligned ZYX uint8 image and previous mask')
    if spacing.shape != (3,) or not np.isfinite(spacing).all() or np.any(spacing <= 0):
        raise ValueError('Expected positive finite XYZ spacing in mm')
    result = previous.astype(bool)
    for index, y, x, _, evidence in _supported_bands(image, result, spacing[::-1], MAX_GROWTH_MM):
        result[index] = _grow(result[index], y, x, evidence > MIN_SUPPORT)
    return result
