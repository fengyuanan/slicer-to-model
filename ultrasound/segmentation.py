import numpy as np
import SimpleITK as sitk
from scipy.ndimage import binary_dilation

from core.io import write_image, write_json
from core.mesh import field_mesh
from core.spatial import image_affine, mask_geometry


LABELS = {'thyroid': 1, 'nodule': 2, 'carotid': 3, 'jugular': 4, 'trachea': 5, 'esophagus': 6}


def export_masks(run, masks, source, output, branch='A', smooth_iterations=0, reduction=0., *,
                 coverage_path=None, validation_status=None, coordinate_frame='W'):
    coverage_path = coverage_path or run/f'coverage_{branch}.mha'
    coverage_image = sitk.ReadImage(str(coverage_path))
    coverage = sitk.GetArrayFromImage(coverage_image).astype(bool)
    output.mkdir(parents=True, exist_ok=False)
    affine = image_affine(coverage_image)
    voxel_volume = np.prod(coverage_image.GetSpacing())
    records = {k: dict(id=v, status='unverified') for k, v in LABELS.items()}
    for name, value in masks.items():
        if name not in records:
            raise ValueError(f'未知组织名 {name}，可用 {list(LABELS)}')
        if isinstance(value, np.ndarray):
            mask = value
        else:
            image = sitk.ReadImage(str(value))
            if not image.IsSameImageGeometryAs(coverage_image):
                raise ValueError(f'{name} 掩膜和灰度体须使用同一物理网格')
            pixels = sitk.GetArrayFromImage(image)
            if not np.isin(pixels, [0, 1, 255]).all():
                raise ValueError(f'{name} 需要独立二值 mask')
            mask = pixels != 0
        outside = int(np.count_nonzero(mask & ~coverage))
        mask = mask & coverage
        write_image(output/f'{name}.mha', mask.astype(np.uint8), coverage_image)
        rec = records[name]
        if validation_status:
            rec['validation_status'] = validation_status
        rec.update(source=source, outside_coverage_voxels=outside, mask=f'{name}.mha', status='empty_in_coverage')
        count, center, box = mask_geometry(mask, affine)
        if not count:
            continue
        # 补零只定义已观察前景的包络，截断情况单独记录。
        padded = np.pad(mask, 1)
        padded_affine = affine.copy()
        padded_affine[:3, 3] -= affine[:3, :3].sum(axis=1)
        raw = field_mesh(0.5 - padded.astype(np.float32), padded, padded_affine)
        processed = raw
        if smooth_iterations:
            processed = processed.smooth_taubin(n_iter=smooth_iterations)
        if reduction:
            processed = processed.decimate_pro(reduction, preserve_topology=True)
        raw.save(output/f'{name}_raw.stl')
        processed.save(output/f'{name}.stl')
        reaches_edge = any(np.take(mask, [0, -1], axis=i).any() for i in range(3))
        rec.update(status='exported', center_xyz_mm=center.tolist(),
                   touches_unknown=bool(reaches_edge or np.any(binary_dilation(mask) & ~coverage)),
                   voxel_volume_mm3=float(count * voxel_volume), raw_surface_mm2=float(raw.area),
                   surface_mm2=float(processed.area), raw_mesh_volume_mm3=float(raw.volume),
                   mesh_volume_mm3=float(processed.volume), raw_stl=f'{name}_raw.stl', stl=f'{name}.stl')
        bounds_field = 'bbox_local_mm' if coordinate_frame == 'local' else 'bbox_world_mm'
        rec[bounds_field] = box.tolist()
    write_json(output/'structures.json', dict(branch=branch, units='mm', coordinate_frame=coordinate_frame,
               mesh_coordinates=f'numeric {coordinate_frame} XYZ; same as MHA physical coordinates',
               slicer_stl_import='LPS (numerical storage convention only)', masks='independent binary, overlap allowed',
               coverage=str(coverage_path.resolve()), smooth_taubin_iterations=smooth_iterations,
               decimate_reduction=reduction, structures=records))
