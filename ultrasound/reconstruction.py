from dataclasses import dataclass
from itertools import product
from time import perf_counter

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
                    array_order='zyx', estimated_A_accumulators_bytes=int(np.prod(self.size))*8)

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


@dataclass(frozen=True)
class KernelConfig:
    normal_radius_mm: float = 1.5
    in_plane_radius_mm: float = 1.5
    spacing_factor: float = 1.1
    min_radius_mm: float = 0.75
    max_radius_mm: float = 3.0
    edge_strength: float = 0.0
    density_strength: float = 0.0

    def __post_init__(self):
        values = np.array(list(self.__dict__.values()))
        if not np.isfinite(values).all() or (values[:5] <= 0).any() or (values[5:] < 0).any():
            raise ValueError('核半径和间距系数须为正，边界和密度系数须非负且有限')
        if self.min_radius_mm > self.max_radius_mm:
            raise ValueError('最小核半径不能大于最大核半径')


class VolumeAccumulator:
    # 保存逐帧累积状态，离线和后续在线入口共用 update()。
    def __init__(self, grid, method='linear', kernel=None):
        if method not in ('nearest', 'linear', 'kernel', 'adaptive'):
            raise ValueError(f'未知插值方法 {method}')
        self.grid = grid
        self.method = method
        self.kernel = kernel or KernelConfig()
        self.total = np.zeros(grid.size[::-1], np.float32)
        self.weight = np.zeros_like(self.total)
        self.frame_count = np.zeros(self.total.shape, np.uint32)
        self.direct = np.zeros(self.total.shape, bool)
        self.previous_center = None
        self.previous_normal = None

    def update(self, image, matrix, *, radii=None, accumulate=True, feature_group=None):
        start = perf_counter()
        xyz = pixel_positions(matrix, image.shape)
        normal = np.cross(matrix[:3, 0], matrix[:3, 1])
        normal /= np.linalg.norm(normal)
        center = (xyz[0, 0] + xyz[-1, -1]) / 2
        gap = None
        if self.previous_center is not None:
            delta = center - self.previous_center
            gap = max(abs(delta @ normal), abs(delta @ self.previous_normal))
        pixels = (xyz - self.grid.origin) / self.grid.spacing
        nearest = np.floor(pixels + 0.5).astype(np.intp)
        size = np.asarray(self.grid.size)
        direct_inside = np.all((nearest >= 0) & (nearest < size), axis=-1)
        x, y, z = nearest[direct_inside].T
        if accumulate:
            self.direct[z, y, x] = True
        touched = np.zeros(self.total.shape, bool)
        normal_radius = plane_radius = None
        use_kernel = self.method in ('kernel', 'adaptive')
        if use_kernel:
            config = self.kernel
            if radii is None:
                normal_radius = config.normal_radius_mm
                plane_radius = config.in_plane_radius_mm
                if self.method == 'adaptive':
                    if gap is not None:
                        normal_radius = config.spacing_factor * gap
                    if config.edge_strength:
                        gradient_squared = np.zeros(image.shape, np.float32)
                        float_image = image.astype(np.float32)
                        for axis, step in ((0, matrix[:3, 1]), (1, matrix[:3, 0])):
                            if image.shape[axis] > 1:
                                gradient = np.gradient(float_image, np.linalg.norm(step), axis=axis)
                                gradient_squared += gradient**2
                        gradient = np.sqrt(gradient_squared)
                        edge = np.clip(gradient / max(float(np.percentile(gradient, 95)), 1e-12), 0, 1)
                        plane_radius = plane_radius / (1 + config.edge_strength * edge)
                normal_radius = float(np.clip(normal_radius, config.min_radius_mm, config.max_radius_mm))
                plane_radius = np.clip(plane_radius, config.min_radius_mm, config.max_radius_mm)
            else:
                normal_radius, plane_radius = radii
            if feature_group is not None:
                feature_group.attrs['normal_radius_mm'] = normal_radius
                feature_group.create_dataset('in_plane_radius_mm', data=plane_radius)
            # 椭球在网格三轴上的投影范围，只访问有限支撑邻域。
            plane_max = float(np.max(plane_radius))
            extent = np.sqrt(plane_max**2 * (1 - normal**2) + normal_radius**2 * normal**2)
            reach = np.ceil(extent / self.grid.spacing).astype(int)
            offsets = product(*(range(-r, r + 1) for r in reach))
        elif self.method == 'nearest':
            offsets = [(0, 0, 0)]
        else:
            offsets = product((0, 1), repeat=3)
        base = nearest if self.method == 'nearest' else np.floor(pixels).astype(np.intp)
        if use_kernel:
            normal_squared = normal_radius**2
            plane_squared = plane_radius**2
        elif self.method == 'linear':
            fraction = pixels - base
        for offset in offsets:
            index = base + offset
            if use_kernel:
                delta = (index - pixels) * self.grid.spacing
                perpendicular = delta @ normal
                parallel_squared = np.maximum(np.sum(delta**2, axis=-1) - perpendicular**2, 0)
                w = np.maximum(0, 1 - perpendicular**2 / normal_squared - parallel_squared / plane_squared)
            elif self.method == 'nearest':
                w = np.ones(image.shape)
            else:
                w = np.prod(np.where(offset, fraction, 1-fraction), axis=-1)
            inside = (w > 0) & np.all((index >= 0) & (index < size), axis=-1)
            x, y, z = index[inside].T
            touched[z, y, x] = True
            if accumulate:
                values = w[inside]
                if self.method == 'adaptive' and self.kernel.density_strength:
                    values = values / (1 + self.kernel.density_strength * self.frame_count[z, y, x])
                np.add.at(self.total, (z, y, x), image[inside] * values)
                np.add.at(self.weight, (z, y, x), values)
        # 一帧内多个像素只计一次，密度不随像素分辨率直接增长。
        self.frame_count[touched] += 1
        self.previous_center, self.previous_normal = center, normal
        return dict(update_seconds=perf_counter()-start, normal_gap_mm=gap,
                    normal_radius_mm=normal_radius, support_voxels=int(touched.sum()))

    def result(self):
        volume = np.divide(self.total, self.weight, out=np.zeros_like(self.total), where=self.weight > 0)
        return volume, self.weight, self.total


def reconstruct(sweep, selected, matrices, grid, method, **options):
    return compound(frames(sweep, selected), matrices, grid, method, **options)


def compound(frame_images, matrices, grid, method, *, kernel=None, profile=None, features=None,
             observation=None):
    state = VolumeAccumulator(grid, method, kernel)
    for i, image in frame_images:
        group = features.create_group(str(i)) if features is not None else None
        record = state.update(image, matrices[i], feature_group=group)
        if profile is not None:
            profile.append(dict(frame_index=int(i), **record))
    if observation is not None:
        observation.update(direct=state.direct, frame_count=state.frame_count)
    return state.result()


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
