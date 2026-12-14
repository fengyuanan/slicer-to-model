import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import SimpleITK as sitk

from core.io import read_json, write_json
from .tables import write_tables


def export_package(run, structures, out, branch='A'):
    manifest = read_json(run / 'manifest.json')
    if manifest['status'] not in ('reconstructed', 'A_complete_B_failed') or branch not in manifest['branches']:
        raise ValueError('空间数据交付需要已完成的标定或解析重建分支')
    structure_dirs = [structures] if isinstance(structures, Path) else list(structures)
    manifests = [read_json(folder / 'structures.json') for folder in structure_dirs]
    records = dict(manifests[0], structures={})
    frame = manifest.get('coordinate_frame', 'W')
    for labels in manifests:
        if labels['branch'] != branch or labels.get('coordinate_frame', 'W') != frame:
            raise ValueError('结构与重建的分支、坐标系须一致')
    manifest['run_id'] = run.name
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    # 完整写好后再成为交付目录，复制失败时不留下貌似完成的包。
    with TemporaryDirectory(prefix='ultrasound-export-', dir=out.parent) as temp:
        package = Path(temp) / 'package'
        package.mkdir()
        for source, target in ((run / f'volume_{branch}.mha', 'grayscale.mha'),
                               (run / f'coverage_{branch}.mha', 'coverage.mha'),
                               (run / 'frame_transforms.npz', 'frame_transforms.npz')):
            shutil.copy2(source, package / target)
        organ_dir = package / 'structures'
        organ_dir.mkdir()
        gray = sitk.ReadImage(str(package / 'grayscale.mha'))
        probabilities = {}
        for index, (folder, labels) in enumerate(zip(structure_dirs, manifests)):
            coverage_source = folder / labels['coverage']
            coverage_name = 'label_coverage.mha' if index == 0 else f'label_coverage_{index}.mha'
            coverage_image = sitk.ReadImage(str(coverage_source))
            if not gray.IsSameImageGeometryAs(coverage_image):
                raise ValueError('标签覆盖与灰度体的物理网格不同')
            shutil.copy2(coverage_source, package / coverage_name)
            fusion_path = folder.parent / 'fusion.json'
            fusion = read_json(fusion_path) if fusion_path.exists() else {}
            for name, record in labels['structures'].items():
                existing = records['structures'].get(name, {})
                if record.get('mask') and existing.get('mask'):
                    raise ValueError(f'组织 {name} 重复，请每类选择一份输出')
                if existing.get('mask'):
                    continue
                record = dict(record)
                if record.get('mask'):
                    record['coverage'] = coverage_name
                    if fusion.get('label') == name:
                        record['threshold'] = fusion['threshold']
                    for field in ('mask', 'raw_stl', 'stl'):
                        if record.get(field):
                            source = folder / record[field]
                            target = f'{name}_raw{source.suffix}' if field == 'raw_stl' else f'{name}{source.suffix}'
                            shutil.copy2(source, organ_dir / target)
                            record[field] = 'structures/' + target
                records['structures'][name] = record
            if fusion:
                label = fusion['label']
                probability_name = 'probability.mha' if index == 0 else f'probability_{label}.mha'
                fusion_name = 'fusion.json' if index == 0 else f'fusion_{label}.json'
                shutil.copy2(fusion_path, package / fusion_name)
                image = sitk.ReadImage(str(folder.parent / 'probability.mha'))
                if not gray.IsSameImageGeometryAs(image):
                    raise ValueError(f'{label} 概率与灰度体的物理网格不同')
                shutil.copy2(folder.parent / 'probability.mha', package / probability_name)
                probabilities[label] = dict(probability=probability_name, coverage=coverage_name, fusion=fusion_name)
        records['coverage'] = 'label_coverage.mha'
        records['coordinate_frame'] = frame
        write_json(package / 'structures.json', records)
        probability = next(iter(probabilities.values()))['probability'] if probabilities else None
        delivery = dict(schema_version=1, coordinate_frame=frame, units='mm', array_order='zyx',
                        grid=manifest['grid'], grayscale='grayscale.mha', coverage='coverage.mha',
                        probability=probability, structures='structures.json', transforms='frame_transforms.npz',
                        calibration=manifest.get('calibration'), reference_status=manifest.get('reference_status'),
                        used_frame_ids=manifest['used_frames'], software=manifest.get('software'),
                        coverage_semantics='zero is unknown; positive interpolation support is observed',
                        mesh_coordinates=records['mesh_coordinates'], probabilities=probabilities,
                        run_id=manifest['run_id'], tables=write_tables(package, manifest, records, branch))
        write_json(package / 'delivery.json', delivery)
        package.replace(out)
    return out / 'delivery.json'
