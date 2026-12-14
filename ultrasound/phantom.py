import numpy as np
import SimpleITK as sitk
from scipy.ndimage import map_coordinates
from scipy.spatial.transform import Rotation

from core.io import digest
from core.spatial import bounds, image_affine, physical_box
from .geometry import ImageGeometry, synchronize
from .openhrf import Sweep
from .reconstruction import pixel_positions


def structures(x, y, z):
    thyroid = ((x/15)**2 + (y/9)**2 + (z/10)**2) <= 1
    nodule = ((x-4)**2 + (y+1)**2 + (z-2)**2) <= 3**2
    return {'thyroid': thyroid, 'nodule': nodule}


def phantom_signal(x, y, z):
    masks = structures(x, y, z)
    return (28 + 0.3*x + 0.15*z + 90*masks['thyroid'] + 70*masks['nodule']).astype(np.float32)


class CTReference:
    """用同一物理坐标采样 CT 灰度和可选的单器官二值标注。"""

    def __init__(self, path, target):
        ct = sitk.ReadImage(str(path), sitk.sitkFloat32)
        affine = image_affine(ct)
        self.origin = affine[:3, 3]
        self.inverse = np.linalg.inv(affine[:3, :3])
        self.gray = sitk.GetArrayFromImage(ct)
        self.center = np.asarray(ct.TransformContinuousIndexToPhysicalPoint(tuple((np.array(ct.GetSize()) - 1) / 2)))
        self.half_size = (28, 18, 22)
        self.metadata = dict(kind='oblique reslices of reference CT', source=str(path.resolve()),
                             intensity_use='CT HU', segmentation_source=None)
        if target is None:
            return
        label, mask_path = target
        image = sitk.ReadImage(str(mask_path))
        if image.GetNumberOfComponentsPerPixel() != 1 or not image.IsSameImageGeometryAs(ct):
            raise ValueError('CT 标注须为与原 CT 同一物理网格的单通道掩膜')
        pixels = sitk.GetArrayViewFromImage(image)
        if not np.isin(pixels, [0, 1, 255]).all() or not pixels.any():
            raise ValueError('CT 标注须为含前景的二值掩膜')
        self.mask = pixels != 0
        box = physical_box(*bounds(self.mask), affine)
        self.center = box.mean(axis=0)
        # 按目标物理包围盒确定视野，四周至少留 3 mm 背景。
        self.half_size = np.ceil((box[1] - box[0]) / 2).astype(int) + 3
        self.metadata.update(source_sha256=digest(path), segmentation_source='supplied CT mask',
                             ct_target=dict(label=label, path=str(mask_path.resolve()), sha256=digest(mask_path),
                                            bbox_xyz_mm=box.tolist(), center_xyz_mm=self.center.tolist(),
                                            coordinate_frame='CT physical LPS (mm)',
                                            reference=f'reference_{label}.mha', frames=f'ct_{label}_frames.h5'))

    def _indices(self, x, y, z):
        xyz = np.stack(np.broadcast_arrays(x, y, z), axis=-1)
        indices = (xyz - self.origin) @ self.inverse.T
        return np.moveaxis(indices[..., ::-1], -1, 0)

    def __call__(self, x, y, z):
        return map_coordinates(self.gray, self._indices(x, y, z), order=1, cval=-1024.)

    def label_at(self, x, y, z):
        return map_coordinates(self.mask, self._indices(x, y, z), order=0, mode='grid-constant')


def synthetic_sweep(count, ct_path=None, *, sampling='uniform', seed=42, ct_mask=None):
    if count < 2:
        raise ValueError('合成扫查至少需要两帧')
    meta = dict(kind='analytic phantom', frame_clock='first transmit, synthetic 0.1 s interval',
                intensity_use='synthetic arbitrary units', segmentation_source='analytic ellipsoids')
    if ct_path is None:
        meta['synthetic_source'] = f'analytic-thyroid-v1/{count}-frames'
        if sampling != 'uniform':
            meta['synthetic_source'] += f'/{sampling}/seed-{seed}'
    meta.update(sampling=sampling, seed=seed)
    center = np.zeros(3)
    half_x, half_y, half_z = 28, 18, 22
    signal = phantom_signal
    if ct_path:
        signal = CTReference(ct_path, ct_mask)
        meta.update(signal.metadata)
        center = signal.center
        half_x, half_y, half_z = signal.half_size
        if ct_mask:
            target = meta['ct_target']
            meta['synthetic_source'] = (f"ct-sweep-v1/{meta['source_sha256']}/{target['sha256']}/"
                                        f"{target['label']}/{count}/{sampling}/{seed}")
    shape = (int(2*half_z + 1), int(2*half_x + 1))
    u = np.array([1., 0, 0]); v = np.array([0., 0, 1])
    basis = np.eye(4)
    basis[:3, :3] = np.column_stack((u, v, np.cross(u, v)))
    basis[:3, 3] = [-half_x, 0, -half_z]
    geometry = ImageGeometry(shape, basis)
    times = np.arange(count) * 0.1
    pose_times = np.linspace(-0.05, times[-1]+0.05, 2*count+1)
    fraction = pose_times / times[-1]
    position_fraction = fraction
    if sampling == 'nonuniform':
        position_fraction = np.sign(fraction) * abs(fraction)**1.8
    elif sampling == 'repeated':
        stops = max(2, count // 3)
        position_fraction = np.round(fraction * stops) / stops
    translations = np.zeros((len(pose_times), 3)) + center
    translations[:, 1] += -half_y + 2*half_y*position_fraction
    if sampling == 'rotating':
        angles = np.column_stack((25*np.sin(np.pi*fraction), 12*np.sin(2*np.pi*fraction)))
        rotations = Rotation.from_euler('xz', angles, degrees=True).as_quat()
    else:
        rotations = Rotation.from_euler('x', 7*np.sin(np.pi*(fraction[:, None]-0.2)), degrees=True).as_quat()
    poses, reasons, max_gap = synchronize(times, pose_times, translations/1000, rotations)
    matrices = poses @ geometry.cropped_affine

    def batches():
        for first in range(0, count, 16):
            images = []
            for local, matrix in enumerate(matrices[first:first+16]):
                xyz = pixel_positions(matrix, shape)
                image = signal(*np.moveaxis(xyz, -1, 0))
                if sampling == 'noisy':
                    rng = np.random.default_rng(np.random.SeedSequence([seed, first+local]))
                    image = image * rng.lognormal(-0.01, 0.14, image.shape)
                images.append(image.astype(np.float32))
            yield first, np.stack(images)

    meta.update(pose_samples=len(pose_times), max_pose_gap_s=max_gap, pose_time_range_s=pose_times[[0, -1]].tolist())
    sweep = Sweep(np.arange(count), 0, times, geometry, poses, reasons, batches, meta)
    return sweep, signal
