import numpy as np
import pyvista as pv
from skimage.measure import marching_cubes

from .spatial import bounds, world_points


def field_mesh(field, mask, affine):
    lo, hi = bounds(mask)
    start, stop = np.maximum(lo - 1, 0), np.minimum(hi + 1, mask.shape)
    crop = tuple(slice(a, b) for a, b in zip(start, stop))
    vertices, triangles, _, _ = marching_cubes(field[crop], level=0, allow_degenerate=False)
    # ZYX→XYZ 是一次反射；再计入 affine 自身的手性。
    if np.linalg.det(affine[:3, :3]) > 0:
        triangles = triangles[:, ::-1]
    points = world_points(vertices + start, affine)
    return pv.PolyData(points, np.column_stack((np.full(len(triangles), 3), triangles)))
