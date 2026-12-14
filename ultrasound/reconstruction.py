from dataclasses import dataclass

import numpy as np
import SimpleITK as sitk
from scipy.ndimage import map_coordinates


@dataclass
class Grid:
    origin: np.ndarray  # 体素中心 (x,y,z)，参考系 W，mm
    size: tuple  # (nx,ny,nz)
    spacing: float

    @classmethod
    def from_planes(cls, geometry, matrices, spacing):
        if spacing <= 0:
            raise ValueError('spacing 必须为正')
        corners = geometry.corners(matrices).reshape(-1, 3)
        origin = corners.min(axis=0)
        # 与 PLUS 自动包围网格相同，取最近的末体素中心。
        size = np.floor((corners.max(axis=0) - origin) / spacing + 0.5).astype(int) + 1
        return cls(origin, tuple(map(int, size)), spacing)

    def info(self):
        return dict(origin_xyz_mm=self.origin.tolist(), size_xyz=self.size, spacing_xyz_mm=[self.spacing]*3,
                    direction=np.eye(3).tolist(), extent_xyz=[[0, n-1] for n in self.size],
                    array_order='zyx')

    def write(self, filename, array):
        image = sitk.GetImageFromArray(array)
        image.SetOrigin(self.origin)
        image.SetSpacing([self.spacing]*3)
        sitk.WriteImage(image, str(filename), True)


def pixel_positions(matrix, shape):
    # M 已含像素间距、裁剪偏移及位姿。向量化展开整张切片。
    rows, cols = shape
    return (matrix[:3, 3] + np.arange(cols)[:, None]*matrix[:3, 0]
            + np.arange(rows)[:, None, None]*matrix[:3, 1])


def frames(sweep, selected):
    for first, batch in sweep.batches():
        for local in np.flatnonzero(selected[first:first+len(batch)]):
            yield first+local, batch[local, sweep.geometry.first_row:]


def difference(a, b, mask):
    delta = a[mask].astype(np.float64) - b[mask]
    if not len(delta):
        return dict(samples=0, mae=None, rmse=None)
    return dict(samples=len(delta), mae=float(np.mean(abs(delta))), rmse=float(np.sqrt(np.mean(delta**2))))


def holdout_error(sweep, holdout, matrices, grid, volume, coverage):
    # 只比较插值邻域全部已观察的像素，空洞不会被解释成低灰度。
    n = 0
    l1 = l2 = 0.0
    cover = coverage.astype(np.float32)
    for i, actual in frames(sweep, holdout):
        positions = (pixel_positions(matrices[i], actual.shape) - grid.origin) / grid.spacing
        zyx = positions[..., ::-1].transpose(2, 0, 1)
        ok = map_coordinates(cover, zyx, order=1) >= 1-1e-6
        predicted = map_coordinates(volume, zyx, order=1, output=np.float32)
        delta = predicted[ok].astype(np.float64) - actual[ok]
        n += len(delta)
        l1 += np.abs(delta).sum()
        l2 += np.square(delta).sum()
    return dict(samples=n, mae=float(l1/n) if n else None, rmse=float(np.sqrt(l2/n)) if n else None)
