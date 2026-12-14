import re
import subprocess
from xml.etree import ElementTree as ET

import numpy as np
import SimpleITK as sitk

from .reconstruction import Grid, frames


def numbers(values):
    return ' '.join(format(float(x), '.16g') for x in values)


def write_sequence(path, sweep, selected, matrices):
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
    with path.open('wb') as file:
        file.write(('\n'.join(header + ['ElementDataFile = LOCAL', ''])).encode('ascii'))
        for _, image in frames(sweep, selected):
            file.write(np.asarray(image, dtype='<f4', order='C').tobytes())


def run_plus(executable, out, sweep, selected, matrices, grid, method):
    out = out.resolve()
    sequence = out/'tracked_frames.mha'
    write_sequence(sequence, sweep, selected, matrices)
    root = ET.Element('PlusConfiguration', version='2.1')
    ET.SubElement(root, 'VolumeReconstruction', ImageCoordinateFrame='Image', ReferenceCoordinateFrame='Reference',
                  OutputSpacing=numbers([grid.spacing]*3), OutputOrigin=numbers(grid.origin),
                  OutputExtent=' '.join(f'0 {n-1}' for n in grid.size),
                  Interpolation='NEAREST_NEIGHBOR' if method == 'nearest' else 'LINEAR', CompoundingMode='MEAN',
                  Optimization='NONE', FillHoles='OFF', NumberOfThreads='1')
    config = out/'plus_recon.xml'
    ET.ElementTree(root).write(config, encoding='utf-8', xml_declaration=True)
    volume, weight = out/'volume_B.mha', out/'weight_B.mha'
    args = [str(executable), f'--config-file={config}', f'--source-seq-file={sequence}',
            f'--output-volume-file={volume}', f'--output-volume-accumulation-file={weight}',
            '--image-to-reference-transform=ImageToReference']
    with (out/'plus.log').open('wb') as log:
        subprocess.run(args, stdout=log, stderr=subprocess.STDOUT, cwd=out, check=True)
    text = (out/'plus.log').read_text(errors='replace')
    used = re.search(r'Number of frames added to the volume:\s*(\d+) out of (\d+)', text)
    if used and int(used[1]) != selected.sum():
        raise ValueError(f'PLUS 只融合了 {used[1]} 帧，详见 {out / "plus.log"}')
    img = sitk.ReadImage(str(volume))
    accum = sitk.ReadImage(str(weight))
    if (not img.IsSameImageGeometryAs(accum) or img.GetSize() != grid.size
            or not np.allclose(img.GetOrigin(), grid.origin, atol=1e-3, rtol=0)
            or not np.allclose(img.GetSpacing(), grid.spacing) or not np.allclose(img.GetDirection(), np.eye(3).ravel())):
        raise ValueError(f'PLUS 输出网格与切片几何不一致，请检查 {config}')
    # PLUS 命令行重新从切片包围盒确定 origin，且 MHA 头舍入坐标。A 使用 B 实际写出的同一网格。
    common = Grid(np.asarray(img.GetOrigin()), img.GetSize(), img.GetSpacing()[0])
    version = re.search(r'\bPlus(?:Lib|App)?(?: version)?[-: ]+(\d+\.\d+[^\s|]*)', text, flags=re.I)
    meta = dict(executable=str(executable), command=args, fused_frames=int(used[1]) if used else None,
                version=version[1] if version else None)
    return common, sitk.GetArrayFromImage(img), sitk.GetArrayFromImage(accum)>0, meta
