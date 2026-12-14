import re
import subprocess
from dataclasses import dataclass, replace
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import SimpleITK as sitk

from core.io import digest, write_image, write_json
from .openhrf import Sweep
from .reconstruction import Grid, frames, pixel_positions


def numbers(values):
    return ' '.join(format(float(x), '.16g') for x in values)


def write_sequence(path, sweep, selected, matrices, *, frame_index=None):
    rows, cols = sweep.geometry.active_shape
    ids = np.flatnonzero(selected)
    header = ['ObjectType = Image', 'NDims = 3', 'BinaryData = True', 'BinaryDataByteOrderMSB = False',
              'CompressedData = False', f'DimSize = {cols} {rows} {len(ids)}', 'ElementSpacing = 1 1 1',
              'Kinds = domain domain list', 'UltrasoundImageOrientation = MF', 'UltrasoundImageType = BRIGHTNESS',
              'ElementType = MET_FLOAT']
    for j, i in enumerate(ids):
        prefix = f'Seq_Frame{j:04d}_'
        header.extend([prefix+'ImageToReferenceTransform = '+numbers(matrices[i].ravel()),
                       prefix+'ImageToReferenceTransformStatus = OK', prefix+'ImageStatus = OK',
                       prefix+f'Timestamp = {sweep.times[i]:.12f}', prefix+f'SourceFrameId = {sweep.ids[i]}'])
        if frame_index is not None:
            row = frame_index[i]
            header.extend([prefix+'SourceSha256 = '+row['source_sha256'],
                           prefix+f'SourceSweepId = {row["sweep_id"]}',
                           prefix+f'SourceSegmentIndex = {row["segment_index"]}'])
    with path.open('wb') as file:
        file.write(('\n'.join(header + ['ElementDataFile = LOCAL', ''])).encode('ascii'))
        for i, image in frames(sweep, selected):
            pixels = np.asarray(image, dtype='<f4', order='C')
            if not np.isfinite(pixels).all():
                raise ValueError(f'源帧 {sweep.ids[i]} 的有效裁剪区包含非有限灰度，无法交给 PLUS')
            file.write(pixels.tobytes())


def direct_sampling(grid, shape, matrices):
    direct = np.zeros(grid.size[::-1], dtype=bool)
    for matrix in matrices:
        pixels = (pixel_positions(matrix, shape) - grid.origin) / grid.spacing
        # 体素中心为整数坐标，半整数归到较大索引。
        nearest = np.floor(pixels + 0.5).astype(np.intp)
        inside = ((nearest >= 0) & (nearest < grid.size)).all(axis=-1)
        x, y, z = nearest[inside].T
        direct[z, y, x] = True
    return direct


def run_plus(executable, out, sweep, selected, matrices, grid, method, *, frame_index=None):
    out = out.resolve()
    sequence = out/'tracked_frames.mha'
    write_sequence(sequence, sweep, selected, matrices, frame_index=frame_index)
    root = ET.Element('PlusConfiguration', version='2.1')
    settings = dict(ImageCoordinateFrame='Image', ReferenceCoordinateFrame='Reference',
                    OutputSpacing=numbers([grid.spacing]*3), OutputOrigin=numbers(grid.origin),
                    OutputExtent=' '.join(f'0 {n-1}' for n in grid.size),
                    Interpolation='NEAREST_NEIGHBOR' if method == 'nearest' else 'LINEAR', CompoundingMode='MEAN',
                    Optimization='NONE', FillHoles='OFF', NumberOfThreads='1')
    ET.SubElement(root, 'VolumeReconstruction', settings)
    config = out/'plus_recon.xml'
    ET.ElementTree(root).write(config, encoding='utf-8', xml_declaration=True)
    volume, weight = out/'volume_B.mha', out/'weight_B.mha'
    args = [str(executable), f'--config-file={config}', f'--source-seq-file={sequence}',
            f'--output-volume-file={volume}', f'--output-volume-accumulation-file={weight}',
            '--image-to-reference-transform=ImageToReference']
    log_path = out/'plus.log'
    with log_path.open('wb') as log:
        try:
            subprocess.run(args, stdout=log, stderr=subprocess.STDOUT, cwd=out, check=True)
        except (OSError, subprocess.CalledProcessError) as err:
            details = f'\n{err}\n命令：{subprocess.list2cmdline(args)}\n'
            log.write(details.encode('utf-8'))
            raise RuntimeError(f'PLUS 执行失败：{err}。日志：{log_path}') from err
    text = log_path.read_text(encoding='utf-8', errors='replace')
    used = re.search(r'Number of frames added to the volume:\s*(\d+) out of (\d+)', text)
    expected = int(selected.sum())
    if used is None:
        raise ValueError(f'PLUS 日志未提供实际融合帧数：{log_path}')
    if (int(used[1]), int(used[2])) != (expected, expected):
        raise ValueError(f'PLUS 实际融合 {used[1]}/{used[2]} 帧，预期 {expected}/{expected}，详见 {log_path}')
    img = sitk.ReadImage(str(volume))
    accum = sitk.ReadImage(str(weight))
    if (not img.IsSameImageGeometryAs(accum) or img.GetSize() != grid.size
            or not np.allclose(img.GetOrigin(), grid.origin, atol=1e-3, rtol=0)
            or not np.allclose(img.GetSpacing(), grid.spacing) or not np.allclose(img.GetDirection(), np.eye(3).ravel())):
        raise ValueError(f'PLUS 输出网格与切片几何不一致，请检查 {config}')
    # PLUS 从切片包围盒确定网格。以 MHA 写出的原点为准。
    common = Grid(np.asarray(img.GetOrigin()), img.GetSize(), img.GetSpacing()[0])
    grayscale = sitk.GetArrayFromImage(img)
    weights = sitk.GetArrayViewFromImage(accum)
    support = weights > 0
    direct = direct_sampling(common, sweep.geometry.active_shape, matrices[selected])
    coverage_path = out/'coverage_B.mha'
    direct_path = out/'direct_sampling_B.mha'
    write_image(coverage_path, support.astype(np.uint8), img)
    write_image(direct_path, direct.astype(np.uint8), img)
    version = re.search(r'\bPlus(?:Lib|App)?(?: version)?[-: ]+(\d+\.\d+[^\s|]*)', text, flags=re.I)
    meta = dict(executable=str(executable), command=args, fused_frames=int(used[1]), sequence_frames=int(used[2]),
                version=version[1] if version else None, settings=settings,
                grid=dict(size_xyz=img.GetSize(), origin_xyz_mm=img.GetOrigin(), spacing_xyz_mm=img.GetSpacing(),
                          direction=np.asarray(img.GetDirection()).reshape(3, 3).tolist(), array_order='zyx',
                          reference_frame='Reference (W)', units='mm'),
                files=dict(grayscale=volume.name, weight=weight.name, interpolation_support=coverage_path.name,
                           direct_sampling=direct_path.name, sequence=sequence.name, config=config.name, log=log_path.name),
                observation=dict(
                    interpolation_support='1 where the exported PLUS accumulation weight > 0',
                    direct_sampling='1 where a finite cropped pixel center maps to the voxel by floor(index + 0.5)',
                    limitation='Nearest-voxel assignment estimates sampling; does not establish an exact voxel-center measurement or pixel footprint.',
                    unknown='Voxels with neither source remain unknown. Gray values alone convey no sampling provenance.',
                    interpolation_support_voxels=int(support.sum()), direct_sampling_voxels=int(direct.sum()),
                    support_only_voxels=int((support & ~direct).sum()), direct_only_voxels=int((direct & ~support).sum()),
                    unknown_voxels=int((~support & ~direct).sum()),
                    nonzero_grayscale_without_positive_weight_voxels=int(((grayscale != 0) & ~support).sum()),
                    exported_weight_dtype=str(weights.dtype)))
    return common, grayscale, support, meta


@dataclass
class PlusSegment:
    source_file: Path
    sweep: Sweep
    selected: np.ndarray
    matrices: np.ndarray  # 源参考系 R <- 裁剪像素，含像素毫米尺度。
    T_W_from_reference: np.ndarray  # 已知刚体变换 W <- R，平移单位 mm。


def prepare_segments(segments):
    """按调用方段序、段内原序拼接，保留原始帧号和时间，不重排时钟。"""
    if not segments:
        raise ValueError('PLUS 多段输入不能为空')
    shape = segments[0].sweep.geometry.active_shape
    sources, index, transformed, seen = [], [], [], set()
    sequence_index = 0
    for segment_index, segment in enumerate(segments):
        sweep = segment.sweep
        selected = np.asarray(segment.selected)
        matrices = np.asarray(segment.matrices)
        transform = np.asarray(segment.T_W_from_reference, dtype=float)
        count = len(sweep.ids)
        if (selected.shape != (count,) or selected.dtype != bool or matrices.shape != (count, 4, 4)
                or len(sweep.times) != count or len(sweep.reasons) != count):
            raise ValueError('段内选帧、时间和变换必须与源帧逐一对应')
        if sweep.geometry.active_shape != shape:
            raise ValueError('PLUS 同一序列的有效裁剪图像尺寸必须一致')
        if (transform.shape != (4, 4) or not np.isfinite(transform).all()
                or not np.allclose(transform[3], [0, 0, 0, 1], atol=1e-12, rtol=0)
                or not np.allclose(transform[:3, :3].T @ transform[:3, :3], np.eye(3), atol=1e-10, rtol=0)
                or not np.isclose(np.linalg.det(transform[:3, :3]), 1, atol=1e-10, rtol=0)):
            raise ValueError('T_W_from_reference 必须是毫米单位的有限刚体变换')
        if (np.any(sweep.reasons[selected] != 'ok') or not np.isfinite(sweep.times[selected]).all()
                or not np.isfinite(matrices[selected]).all()):
            raise ValueError('选中帧必须有有效时间和像素变换')
        source = segment.source_file.resolve()
        # 子集文件可沿用上游清单的原始源哈希，同时另记实际输入文件哈希。
        file_hash = digest(source)
        source_hash = sweep.metadata.get('source_sha256') or file_hash
        sources.append(dict(segment_index=segment_index, source_file=str(source), source_sha256=source_hash,
                            input_file_sha256=file_hash, sweep_id=int(sweep.sweep_id), source_frames=count,
                            selected_frames=int(selected.sum()), T_W_from_reference=transform.tolist()))
        transformed.append(transform @ matrices)
        for i in range(count):
            key = (source_hash, int(sweep.sweep_id), int(sweep.ids[i]))
            if key in seen:
                raise ValueError(f'源帧联合标识重复：{key}，应先由选帧端去重')
            seen.add(key)
            index.append(dict(source_file=str(source), source_sha256=source_hash, sweep_id=key[1], frame_id=key[2],
                              timestamp_s=float(sweep.times[i]) if np.isfinite(sweep.times[i]) else None,
                              segment_index=segment_index, segment_frame_index=i,
                              sequence_index=sequence_index if selected[i] else None,
                              exclusion_reason=None if selected[i] else (
                                  str(sweep.reasons[i]) if sweep.reasons[i] != 'ok' else 'not_selected')))
            sequence_index += int(selected[i])
    if not sequence_index:
        raise ValueError('PLUS 多段输入没有选中帧')

    def batches():
        first = 0
        for segment in segments:
            for i, image in frames(segment.sweep, np.ones(len(segment.sweep.ids), dtype=bool)):
                yield first + i, image[None]
            first += len(segment.sweep.ids)

    geometry = replace(segments[0].sweep.geometry, shape=shape, first_row=0,
                       image_from_pixel=segments[0].sweep.geometry.cropped_affine)
    matrices = np.concatenate(transformed)
    sweep = Sweep(np.concatenate([s.sweep.ids for s in segments]), -1,
                  np.concatenate([s.sweep.times for s in segments]), geometry,
                  np.concatenate([s.T_W_from_reference @ s.sweep.end_poses for s in segments]),
                  np.concatenate([s.sweep.reasons for s in segments]), batches,
                  dict(kind='known-geometry multi-segment PLUS input'))
    selected = np.concatenate([s.selected for s in segments])
    provenance = dict(identity_fields=['source_sha256', 'sweep_id', 'frame_id'],
                      ordering='caller segment order, then source frame order; original timestamps retained',
                      reference_frame='W (mm)', sources=sources, frames=index)
    return sweep, selected, matrices, provenance


def run_plus_segments(executable, out, segments, grid, method='linear'):
    sweep, selected, matrices, index = prepare_segments(segments)
    out = out.resolve()
    write_json(out/'sequence_index.json', index)
    np.savez(out/'frame_transforms.npz', frame_id=sweep.ids, frame_time_s=sweep.times, selected=selected,
             segment_index=[row['segment_index'] for row in index['frames']],
             T_W_from_cropped_pixel=matrices)
    actual, volume, support, meta = run_plus(executable, out, sweep, selected, matrices, grid, method,
                                           frame_index=index['frames'])
    meta['files'].update(sequence_index='sequence_index.json', frame_transforms='frame_transforms.npz')
    meta['source_segments'] = index['sources']
    return actual, volume, support, meta
