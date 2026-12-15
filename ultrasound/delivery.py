"""把 PLUS 原件及逐类标注复制成可移动的毫米坐标交付包。"""
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import SimpleITK as sitk

from core.io import digest, read_json, write_json
from .optimization import load_plus_run
from .tables import write_tables


def copy_structures(folders, package, gray, frame):
    target = package / 'structures'
    target.mkdir()
    records = dict(branch='B', coordinate_frame=frame, units='mm', coverage='coverage.mha',
                   mesh_coordinates=f'numeric {frame} XYZ; same as MHA physical coordinates', structures={})
    for folder in folders:
        labels = read_json(folder / 'structures.json')
        if labels['branch'] != 'B' or labels['coordinate_frame'] != frame or labels['units'] != 'mm':
            raise ValueError('结构与 PLUS 体的坐标系和单位须一致')
        for name, item in labels['structures'].items():
            if not item.get('mask'):
                continue
            if name in records['structures']:
                raise ValueError(f'组织 {name} 重复，请每类选择一份输出')
            record = dict(item)
            for key in ('mask', 'coverage', 'probability', 'weight', 'raw_stl', 'stl'):
                if not item.get(key):
                    continue
                src = folder / item[key]
                if key in ('raw_stl', 'stl'):
                    filename = name + ('_raw.stl' if key == 'raw_stl' else '.stl')
                else:
                    if not gray.IsSameImageGeometryAs(sitk.ReadImage(str(src))):
                        raise ValueError(f'{name} 的 {key} 与 PLUS 灰度体的物理网格不同')
                    filename = f'{name}.mha' if key == 'mask' else f'{name}_{key}.mha'
                shutil.copy2(src, target / filename)
                record[key] = 'structures/' + filename

            if item.get('provenance'):
                details = read_json(folder / item['provenance'])
                # 只随包交付来源标识和哈希，原始 HDF5 仍由采集方保管。
                for source in details.get('inputs', []):
                    source['original_filename'] = Path(source.pop('path')).name
                if 'input_mask' in details:
                    source = folder / details.pop('input_mask')
                    details['original_mask'] = dict(filename=source.name, sha256=digest(source))
                for key in ('probability', 'weight', 'coverage'):
                    if key in record:
                        details[key] = Path(record[key]).name
                if 'threshold' in details:
                    record['threshold'] = details['threshold']
                record['provenance'] = f'structures/{name}_source.json'
                write_json(package / record['provenance'], details)
            records['structures'][name] = record
    if not records['structures']:
        raise ValueError('交付至少需要一个组织掩膜')
    write_json(package / 'structures.json', records)
    return records


def export_package(run, structures, out):
    if out.exists():
        raise FileExistsError(out)
    loaded = load_plus_run(run / 'manifest.json')
    manifest, plus = loaded.manifest, loaded.manifest['plus']
    frame = manifest.get('coordinate_frame', 'W')
    provenance = loaded.provenance
    source = provenance.get('source') or provenance['reference_provenance']['source']
    calibration = provenance.get('calibration') or provenance['reference_provenance']['calibration']
    folders = [structures] if isinstance(structures, Path) else structures
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='ultrasound-export-', dir=out.parent) as temp:
        package = Path(temp) / 'package'
        package.mkdir()
        files = dict(grayscale='grayscale.mha', interpolation_support='coverage.mha',
                     weight='weight.mha', direct_sampling='direct_sampling.mha',
                     frame_transforms='frame_transforms.npz', config='plus_recon.xml', log='plus.log')
        for field, filename in files.items():
            shutil.copy2(loaded.files[field], package / filename)
        if 'sequence_index' in provenance:
            files['sequence_index'] = 'sequence_index.json'
            index = provenance['sequence_index']
            for entry in index['sources'] + index['frames']:
                entry['source_file'] = Path(entry['source_file']).name
            write_json(package / files['sequence_index'], index)
        gray = loaded.baseline.grayscale
        records = copy_structures(folders, package, gray, frame)
        optimization = dict(manifest.get('optimization', dict(enabled=False, skip_reason='not_run')))
        if optimization.get('prediction_mask'):
            prediction = sitk.ReadImage(str(run / optimization['prediction_mask']))
            if not gray.IsSameImageGeometryAs(prediction):
                raise ValueError('预测区与 PLUS 网格不同')
            count = int(np.count_nonzero(sitk.GetArrayViewFromImage(prediction)))
            if count and optimization.get('skip_reason'):
                raise ValueError('网络跳过时预测区必须为空')
            optimization.update(prediction_mask='prediction_mask.mha', prediction_voxels=count)
            shutil.copy2(run / manifest['optimization']['prediction_mask'], package / 'prediction_mask.mha')
        split = provenance['split']
        origin = source.get('synthetic_source') or source.get('source_sha256') or manifest.get('local_sha256')
        summary = dict(schema_version=2, run_id=manifest['run_id'], kind=source['kind'],
                       case_id=origin, sweep_id=manifest.get('sweep_id', 'multiple' if 'sequence_index' in files else 0),
                       coordinate_frame=frame, units='mm', array_order='zyx', grid=plus['grid'],
                       grayscale=files['grayscale'], coverage=files['interpolation_support'],
                       weight=files['weight'], direct_sampling=files['direct_sampling'],
                       transforms=files['frame_transforms'], structures='structures.json',
                       calibration=calibration, software=manifest.get('software'), optimization=optimization,
                       mesh_coordinates=records['mesh_coordinates'], source=source,
                       source_frames=split['source_frames'], valid_pose_frames=manifest.get('valid_pose_frames'),
                       used_frames=split['used_frames'], holdout_frames=split['holdout_frames'],
                       plus=dict(version=plus['version'], settings=plus['settings'], files=files,
                                 fused_frames=plus['fused_frames'], observation=plus['observation']),
                       reference_status='independent_reference_not_supplied')
        if 'selection' in manifest:
            summary['selection'] = manifest['selection']
        summary['tables'] = write_tables(package, summary, records)
        write_json(package / 'delivery.json', summary)
        package.replace(out)
    return out / 'delivery.json'
