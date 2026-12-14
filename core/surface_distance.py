import numpy as np
from vtkmodules.vtkCommonCore import reference
from vtkmodules.vtkCommonDataModel import vtkStaticCellLocator

SAMPLES_PER_DIRECTION = 10_000
SAMPLE_SEED = 20261125


# 按三角形面积选面，在面内均匀采样，再查询目标网格的最近表面点。
def sample_to_surface(source, target, rng, count):
    faces = source.faces.reshape(-1, 4)[:, 1:]
    triangles = source.points[faces].astype(float, copy=False)
    weights = np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]), axis=1)
    samples = triangles[rng.choice(len(weights), count, p=weights / weights.sum())]
    u = np.sqrt(rng.random(count))
    v = rng.random(count)
    points = (1 - u)[:, None] * samples[:, 0] + (u * (1 - v))[:, None] * samples[:, 1] + (u * v)[:, None] * samples[:, 2]

    locator = vtkStaticCellLocator()
    locator.SetDataSet(target)
    locator.BuildLocator()
    closest, cell, sub, squared = [0., 0., 0.], reference(0), reference(0), reference(0.)
    distances = np.empty(count)
    for i, point in enumerate(points):
        locator.FindClosestPoint(point, closest, cell, sub, squared)
        distances[i] = squared.get()
    return np.sqrt(distances, out=distances)


def surface_distances(source, target, *, tolerance_mm=None):
    rng = np.random.default_rng(SAMPLE_SEED)
    forward = sample_to_surface(source, target, rng, SAMPLES_PER_DIRECTION)
    backward = sample_to_surface(target, source, rng, SAMPLES_PER_DIRECTION)
    distances = np.concatenate((forward, backward))
    assd = float(distances.mean())
    stats = {"surface_mean_mm": assd, "surface_p95_mm": float(np.percentile(distances, 95)),
             "assd_mm": assd, "hd95_mm": float(max(np.percentile(forward, 95), np.percentile(backward, 95)))}
    if tolerance_mm is not None:
        stats.update(surface_max_mm=float(distances.max()),
                     surface_overlap_at_tol=float(np.mean(distances <= tolerance_mm)))
    return stats
