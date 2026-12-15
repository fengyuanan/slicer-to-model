from os.path import relpath
from pathlib import Path
from shutil import copyfile
from time import perf_counter

import numpy as np
import SimpleITK as sitk
from scipy.ndimage import binary_dilation

from core.io import write_image, write_json
from core.mesh import field_mesh
from core.spatial import image_affine, mask_geometry
from core.surface_distance import SAMPLE_SEED, SAMPLES_PER_DIRECTION, sample_to_surface


LABELS = {'thyroid': 1, 'nodule': 2, 'carotid': 3, 'jugular': 4, 'trachea': 5, 'esophagus': 6}


def _relative_path(path, directory):
    # Windows 跨盘来源保留绝对路径，同盘来源随交付目录使用相对路径。
    path, directory = Path(path).resolve(), Path(directory).resolve()
    try:
        return Path(relpath(path, directory)).as_posix()
    except ValueError:
        return str(path)


def _mesh_topology(mesh):
    stats = dict(faces=mesh.n_cells, valid=False)
    if not mesh.n_cells or not mesh.is_all_triangles or not np.isfinite(mesh.points).all():
        return stats
    open_edges = mesh.n_open_edges  # PyVista 同时计入边界边和非流形边。
    areas = mesh.compute_cell_sizes(length=False, volume=False)['Area']
    connected = mesh.connectivity()
    faces = np.bincount(connected.cell_data['RegionId'])
    vertices = np.bincount(connected.point_data['RegionId'])
    stats.update(components=len(faces), component_faces=faces.tolist(), open_or_nonmanifold_edges=open_edges)
    if not open_edges:
        # 每条边有两个邻接三角形，故每个分量的 V-E+F = V-F/2。
        stats['component_euler'] = (vertices - faces // 2).tolist()
        volume = float(mesh.volume)
        stats['valid'] = bool(np.isfinite(areas).all() and (areas > 0).all() and np.isfinite(volume) and volume > 0)
        if stats['valid']:
            stats['volume_mm3'] = volume
    return stats


def _reduce_mesh(raw, reduction, report):
    report.update(method='decimate_pro_preserve_topology', status='fallback_raw', raw=_mesh_topology(raw))
    if not report['raw']['valid']:
        report['reason'] = 'invalid_raw_mesh'
        return raw

    start = perf_counter()
    try:
        candidate = raw.copy().decimate_pro(reduction, preserve_topology=True)
    except (RuntimeError, ValueError) as exc:
        report.update(reason='decimation_error', error=str(exc), decimation_seconds=perf_counter() - start)
        return raw
    report['decimation_seconds'] = perf_counter() - start

    start = perf_counter()
    before, after = report['raw'], _mesh_topology(candidate)
    report['candidate'] = after
    if not after['valid']:
        report['reason'] = 'invalid_candidate_mesh'
    elif sorted(before['component_euler']) != sorted(after['component_euler']):
        report['reason'] = 'component_topology_changed'
    elif after['faces'] >= before['faces']:
        report['reason'] = 'no_face_reduction'
    else:
        rng = np.random.default_rng(SAMPLE_SEED)
        directions = {}
        for key, source, target in (('raw_to_reduced', raw, candidate), ('reduced_to_raw', candidate, raw)):
            distances = sample_to_surface(source, target, rng, SAMPLES_PER_DIRECTION)
            directions[key] = dict(p95_mm=float(np.percentile(distances, 95)), max_mm=float(distances.max()))
        report.update(status='reduced', actual_reduction=1 - after['faces'] / before['faces'],
                      volume_change_pct=100 * (after['volume_mm3'] / before['volume_mm3'] - 1),
                      surface_error=dict(samples_per_direction=SAMPLES_PER_DIRECTION, seed=SAMPLE_SEED,
                                         hd95_mm=max(d['p95_mm'] for d in directions.values()),
                                         sampled_max_mm=max(d['max_mm'] for d in directions.values()), **directions))
    report['evaluation_seconds'] = perf_counter() - start
    return candidate if report['status'] == 'reduced' else raw


def export_masks(run, masks, source, output, branch='B', reduction=0., *,
                 coverage_path=None, validation_status=None, coordinate_frame='W',
                 coverage_paths=None, probability_paths=None, weight_paths=None, provenance=None):
    """统一导出独立二值掩膜，每类文件及来源清单均相对 structures.json 所在目录。"""
    if not 0 <= reduction < 1:
        raise ValueError('删面比例须在 [0,1)')
    coverage_path = coverage_path or run/f'coverage_{branch}.mha'
    coverage_image = sitk.ReadImage(str(coverage_path))
    volume_path = run/f'volume_{branch}.mha'
    if volume_path.exists() and not coverage_image.IsSameImageGeometryAs(sitk.ReadImage(str(volume_path))):
        raise ValueError('覆盖图和灰度体须使用同一物理网格')
    coverage_paths = coverage_paths or {}
    probability_paths = probability_paths or {}
    weight_paths = weight_paths or {}
    provenance = provenance or {}
    shared_coverage = sitk.GetArrayFromImage(coverage_image).astype(bool)
    output.mkdir(parents=True, exist_ok=False)
    write_image(output/'coverage.mha', shared_coverage.astype(np.uint8), coverage_image)
    affine = image_affine(coverage_image)
    voxel_volume = np.prod(coverage_image.GetSpacing())
    records = {k: dict(id=v, status='unverified') for k, v in LABELS.items()}
    for name, value in masks.items():
        if name not in records:
            raise ValueError(f'未知组织名 {name}，可用 {list(LABELS)}')
        label_coverage_path = coverage_paths.get(name, coverage_path)
        label_coverage_image = sitk.ReadImage(str(label_coverage_path))
        if not label_coverage_image.IsSameImageGeometryAs(coverage_image):
            raise ValueError(f'{name} 标签覆盖和灰度体须使用同一物理网格')
        coverage = shared_coverage & (sitk.GetArrayFromImage(label_coverage_image) != 0)
        if isinstance(value, np.ndarray):
            mask = value
        else:
            image = sitk.ReadImage(str(value))
            if not image.IsSameImageGeometryAs(coverage_image):
                raise ValueError(f'{name} 掩膜和灰度体须使用同一物理网格')
            mask = sitk.GetArrayFromImage(image)
        if mask.shape != coverage.shape or not np.isin(mask, [0, 1, 255]).all():
            raise ValueError(f'{name} 需要同一网格上的独立二值 mask')
        mask = mask != 0
        outside = int(np.count_nonzero(mask & ~coverage))
        mask = mask & coverage
        write_image(output/f'{name}.mha', mask.astype(np.uint8), coverage_image)
        write_image(output/f'{name}_coverage.mha', coverage.astype(np.uint8), coverage_image)
        rec = records[name]
        validation = validation_status.get(name) if isinstance(validation_status, dict) else validation_status
        if validation:
            rec['validation_status'] = validation
        rec.update(source=source.get(name) if isinstance(source, dict) else source,
                   outside_coverage_voxels=outside, mask=f'{name}.mha',
                   status='empty_in_coverage' if coverage.any() else 'unobserved',
                   coverage=f'{name}_coverage.mha', observed_voxels=int(coverage.sum()))
        for field, paths in (('probability', probability_paths), ('weight', weight_paths)):
            if name in paths:
                path = paths[name]
                image = sitk.ReadImage(str(path))
                if not image.IsSameImageGeometryAs(coverage_image):
                    raise ValueError(f'{name} {field} 和灰度体须使用同一物理网格')
                rec[field] = f'{name}_{field}.mha'
                sitk.WriteImage(image, str(output/rec[field]), True)
        details = {'source': rec['source'], 'validation_status': validation, **provenance.get(name, {})}
        if not isinstance(value, np.ndarray):
            details['input_mask'] = _relative_path(value, output)
        if details.get('status') == 'no_source_match':
            rec['status'] = 'no_source_match'
        if 'label_status' in details:
            rec['label_status'] = details['label_status']
        details.update({key: rec[key] for key in ('coverage', 'probability', 'weight') if key in rec})
        rec['provenance'] = f'{name}_source.json'
        write_json(output/rec['provenance'], details)
        count, center, box = mask_geometry(mask, affine)
        if not count:
            continue
        # 补零只定义已观察前景的包络，截断情况单独记录。
        padded = np.pad(mask, 1)
        padded_affine = affine.copy()
        padded_affine[:3, 3] -= affine[:3, :3].sum(axis=1)
        start = perf_counter()
        raw = field_mesh(0.5 - padded.astype(np.float32), padded, padded_affine)
        report = dict(status='not_requested', marching_cubes_seconds=perf_counter() - start, raw=dict(faces=raw.n_cells))
        raw_path, stl_path = output/f'{name}_raw.stl', output/f'{name}.stl'
        raw.save(raw_path)
        processed = _reduce_mesh(raw, reduction, report) if reduction else raw
        if processed is raw:
            copyfile(raw_path, stl_path)
        else:
            processed.save(stl_path)
        reaches_edge = any(np.take(mask, [0, -1], axis=i).any() for i in range(3))
        rec.update(status='exported', center_xyz_mm=center.tolist(),
                   touches_unknown=bool(reaches_edge or np.any(binary_dilation(mask) & ~coverage)),
                   voxel_volume_mm3=float(count * voxel_volume), raw_surface_mm2=float(raw.area),
                   surface_mm2=float(processed.area), raw_mesh_volume_mm3=float(raw.volume),
                   mesh_volume_mm3=float(processed.volume), raw_stl=raw_path.name, stl=stl_path.name,
                   mesh_reduction=report)
        bounds_field = 'bbox_local_mm' if coordinate_frame == 'local' else 'bbox_world_mm'
        rec[bounds_field] = box.tolist()
    write_json(output/'structures.json', dict(branch=branch, units='mm', coordinate_frame=coordinate_frame,
               mesh_coordinates=f'numeric {coordinate_frame} XYZ; same as MHA physical coordinates',
               slicer_stl_import='LPS (numerical storage convention only)', masks='independent binary, overlap allowed',
               coverage='coverage.mha',
               decimate_reduction=reduction, structures=records))
    return output/'structures.json'
