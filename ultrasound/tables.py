"""从交付包中的实际掩膜生成可复算的病例级 CSV。"""
import csv

import numpy as np
import SimpleITK as sitk

from core.spatial import image_affine, mask_geometry


def write_tables(package, manifest, records):
    gray = sitk.ReadImage(str(package / 'grayscale.mha'))
    coverage = sitk.GetArrayFromImage(sitk.ReadImage(str(package / 'coverage.mha'))) != 0
    spacing = np.asarray(gray.GetSpacing())
    affine = image_affine(gray)
    axes = affine[:3, :3]
    voxel_volume = abs(np.linalg.det(axes))
    slice_area = np.linalg.norm(np.cross(axes[:, 0], axes[:, 1]))
    common = dict(case_id=manifest['case_id'], sweep_id=manifest['sweep_id'], run_id=manifest['run_id'])
    samples = sitk.ReadImage(str(package / manifest['direct_sampling']))
    sampled = sitk.GetArrayViewFromImage(samples) != 0
    opt = manifest['optimization']
    plus = manifest['plus']
    calibration = manifest.get('calibration') or {}
    verification = calibration.get('verification', {})
    independent = verification.get('independent', {})
    crossing = verification.get('cross_sweep', {})
    runs = [dict(common, source=manifest['source'].get('file') or manifest['case_id'],
                 kind=manifest['kind'], calibration_source=calibration.get('source'),
                 coordinate_frame=records.get('coordinate_frame', 'W'),
                 calibration_rms_mm=independent.get('rms_error_mm'), calibration_max_error_mm=independent.get('max_error_mm'),
                 calibration_point_count=independent.get('point_count'), calibration_id=calibration.get('calibration_id'),
                 cross_sweep_pairs=crossing.get('point_count'), cross_sweep_rms_mm=crossing.get('rms_error_mm'),
                 cross_sweep_max_error_mm=crossing.get('max_error_mm'), tolerance_mm=verification.get('tolerance_mm'),
                 plus_version=plus['version'], method=plus['settings']['Interpolation'],
                 compounding=plus['settings']['CompoundingMode'], fill_holes=plus['settings']['FillHoles'],
                 optimization_enabled=opt['enabled'], skip_reason=opt.get('skip_reason'),
                 total_frames=manifest['source_frames'], valid_pose_frames=manifest['valid_pose_frames'],
                 fused_frames=plus['fused_frames'], holdout_frames=len(manifest['holdout_frames']),
                 direct_sampling_estimate_voxels=int(sampled.sum()), direct_sampling_estimate_fraction=float(sampled.mean()),
                 prediction_voxels=opt.get('prediction_voxels'), prediction_fraction=opt.get('prediction_voxels', 0)/coverage.size,
                 size_x=gray.GetSize()[0], size_y=gray.GetSize()[1], size_z=gray.GetSize()[2],
                 spacing_x_mm=spacing[0], spacing_y_mm=spacing[1], spacing_z_mm=spacing[2],
                 supported_voxels=int(coverage.sum()), supported_fraction=float(coverage.mean()),
                 manifest='delivery.json')]
    structures, slices, evaluations = [], [], []
    masks = {}
    for name, record in records['structures'].items():
        if record.get('mask'):
            image = sitk.ReadImage(str(package / record['mask']))
            if not gray.IsSameImageGeometryAs(image):
                raise ValueError(f'{name} 掩膜与灰度体的物理网格不同')
            masks[name] = sitk.GetArrayFromImage(image) != 0
    for name, record in records['structures'].items():
        identity = dict(common, label=name, label_id=record['id'], instance_id=record.get('instance_id'))
        row = dict(identity, laterality=record.get('laterality'), mask=record.get('mask'),
                   coverage=record['coverage'], provenance=record.get('provenance'),
                   raw_stl=record.get('raw_stl'), stl=record.get('stl'),
                   mesh_status=record.get('mesh_reduction', {}).get('status'),
                   label_status=record.get('label_status'), source=record.get('source'), status=record['status'],
                   validation_status=record.get('validation_status', 'unverified'),
                   threshold=record.get('threshold'), voxel_count=None, volume_mm3=None, volume_ml=None,
                   center_x_mm=None, center_y_mm=None, center_z_mm=None,
                   bbox_min_x_mm=None, bbox_min_y_mm=None, bbox_min_z_mm=None,
                   bbox_max_x_mm=None, bbox_max_y_mm=None, bbox_max_z_mm=None,
                   bbox_size_x_mm=None, bbox_size_y_mm=None, bbox_size_z_mm=None,
                   raw_surface_mm2=record.get('raw_surface_mm2'),
                   touches_unknown=record.get('touches_unknown'),
                   completeness=record.get('completeness', 'unreviewed'), within_thyroid_fraction=None,
                   within_thyroid_reason='not_applicable')
        if name in masks:
            mask = masks[name]
            count, center, box = mask_geometry(mask, affine)
            volume = float(count * voxel_volume)
            if count:
                for i, axis in enumerate('xyz'):
                    row[f'center_{axis}_mm'] = float(center[i])
                    row[f'bbox_min_{axis}_mm'] = float(box[0, i])
                    row[f'bbox_max_{axis}_mm'] = float(box[1, i])
                    row[f'bbox_size_{axis}_mm'] = float(box[1, i] - box[0, i])
            label_coverage = sitk.ReadImage(str(package / record.get('coverage', records['coverage'])))
            if not gray.IsSameImageGeometryAs(label_coverage):
                raise ValueError(f'{name} 标签覆盖与灰度体的物理网格不同')
            observed = sitk.GetArrayFromImage(label_coverage) != 0
            if np.any(mask & ~observed):
                raise ValueError(f'{name} 掩膜包含无标签支撑的前景')
            if observed.any():
                row.update(voxel_count=count, volume_mm3=volume, volume_ml=volume / 1000)
            for k, layer in enumerate(mask):
                supported = int(observed[k].sum())
                layer_count = int(layer.sum()) if supported else None
                slices.append(dict(identity, k=k, voxel_count=layer_count,
                                   area_mm2=float(layer_count * slice_area) if supported else None,
                                   label_supported_voxels=supported))
            if name == 'nodule':
                row['within_thyroid_reason'] = 'thyroid_missing_or_coverage_incomplete'
                if count and 'thyroid' in masks:
                    thyroid_record = records['structures']['thyroid']
                    thyroid_coverage = sitk.GetArrayFromImage(sitk.ReadImage(str(
                        package / thyroid_record.get('coverage', records['coverage'])))) != 0
                    if thyroid_coverage[mask].all() and not record.get('touches_unknown', True):
                        row['within_thyroid_fraction'] = float((mask & masks['thyroid']).sum() / count)
                        row['within_thyroid_reason'] = 'computed_on_supported_nodule'
        structures.append(row)
        evaluations.append(dict(identity, dimension='3D', reference=None, evaluation_region=None,
                                dice=None, iou=None, assd_mm=None, hd95_mm=None,
                                centroid_error_mm=None, relative_volume_error_pct=None,
                                reason='independent_reference_not_supplied'))
    folder = package / 'tables'
    folder.mkdir()
    paths = {}
    for name, rows in [('runs', runs), ('structures', structures), ('slices', slices), ('evaluation', evaluations)]:
        path = folder / f'{name}.csv'
        with path.open('w', encoding='utf-8-sig', newline='') as handle:
            fields = list(rows[0]) if rows else list(common) + ['label', 'label_id', 'instance_id', 'k',
                                                               'voxel_count', 'area_mm2', 'label_supported_voxels']
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for row in rows:
                writer.writerow({key: 'NA' if value is None else value for key, value in row.items()})
        paths[name] = f'tables/{name}.csv'
    return paths
