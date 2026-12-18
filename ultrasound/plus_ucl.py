"""Reconstruct paired UCL forearm sweeps in the NDI tracker frame with PLUS 2.9."""

import argparse
import csv
import hashlib
import json
import re
import subprocess
import tempfile
import zipfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import SimpleITK as sitk
from scipy import ndimage

from .plus import numbers


ARCHIVE = 'Freehand_US_data.zip'
ZIP_MD5 = '0934d552a8de9c81ef1924c955f08a7b'
CALIB_MD5 = '97b69cbb999e5ae048696485d54efeea'
UCL_REVISION = '37ed8e20c482304267f189a47ca044ceb4ec3741'
DELAY = 4  # ucl-candi/freehand data/prep.py and data/utils.py
WIDTH, HEIGHT = 640, 480
CORNERS = np.array([[x, y, 0, 1] for x in (0, WIDTH-1) for y in (0, HEIGHT-1)]).T


def write_json(path, data):
    tmp = path.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    tmp.replace(path)


def verify(path, expected):
    with path.open('rb') as f:
        actual = hashlib.file_digest(f, 'md5').hexdigest()
    if actual != expected:
        raise ValueError(f'{path.name} MD5 {actual}, expected {expected}')


def calibration(path):
    verify(path, CALIB_MD5)
    rows = list(csv.reader(path.read_text(encoding='utf-8-sig').splitlines()))
    scale = np.asarray(rows[1:5], dtype=float)
    image_to_probe = np.asarray(rows[6:10], dtype=float)
    seconds = float(rows[11][0].removesuffix('s'))
    # Original raster, so the resize factor in UCL data/calib.py is one.
    return image_to_probe @ scale, dict(pixel_to_mm=scale.tolist(),
                                        image_mm_to_probe=image_to_probe.tolist(),
                                        delay_s=seconds, delay_frames=DELAY)


def scans_for_subject(archive, subject):
    root = f'Freehand_US_data/{subject}/'
    rows = list(csv.DictReader(archive.read(root+'valid_frames.csv').decode('utf-8-sig').splitlines()))
    scans = {}
    for row in rows:
        name = row['scan_name'].strip()
        side, kind, trajectory, _ = name.split('_', 3)
        key = side, kind, trajectory
        if key in scans or side not in ('LH', 'RH') or kind not in ('Ver', 'Par') or trajectory not in ('L', 'C', 'S'):
            raise ValueError(f'{subject} ambiguous scan {name}')
        scans[key] = root+name, int(row['start']), int(row['end'])
    return scans


@dataclass
class Scan:
    pixels: np.ndarray
    mask: np.ndarray
    times: np.ndarray
    matrices: np.ndarray
    normal: np.ndarray
    info: dict


def select_frames(fields, count, start, end):
    if not 0 <= start < end <= count:
        raise ValueError(f'invalid crop [{start}, {end}) for {count} frames')
    ids, poses, times, deltas, rejected = [], [], [], [], {}
    for i in range(start, end):
        image, pose = f'Seq_Frame{i:04d}_', f'Seq_Frame{i+DELAY:04d}_'
        if i+DELAY >= count:
            rejected[i] = 'no delayed pose'
        elif fields[image+'ImageStatus'] != 'OK':
            rejected[i] = 'image '+fields[image+'ImageStatus']
        elif fields[pose+'ProbeToTrackerTransformStatus'] != 'OK':
            rejected[i] = 'probe '+fields[pose+'ProbeToTrackerTransformStatus']
        else:
            matrix = np.array(fields[pose+'ProbeToTrackerTransform'].split(), float).reshape(4, 4)
            t = float(fields[image+'Timestamp'])
            dt = float(fields[pose+'Timestamp']) - t
            if not np.isfinite(matrix).all() or not np.isfinite([t, dt]).all():
                rejected[i] = 'nonfinite pose or time'
                continue
            ids.append(i)
            poses.append(matrix)
            times.append(t)
            deltas.append(dt)
    if not ids or np.any(np.diff(times) <= 0):
        raise ValueError('empty selection or unordered timestamps')
    return ids, np.stack(poses), np.asarray(times), np.asarray(deltas), rejected


def sector_mask(pixels):
    # Identify the connected changing fan once per sequence. Keep zeros inside it.
    labels, count = ndimage.label(np.ptp(pixels, axis=0) > 0)
    if not count:
        raise ValueError('no varying ultrasound pixels')
    return labels == np.bincount(labels.ravel())[1:].argmax()+1


def read_scan(archive, row, pixel_to_probe, work):
    name, start, end = row
    # SimpleITK handles the original compressed MetaImage payload and frame metadata.
    path = work/'source.mha'
    with archive.open(name) as src, path.open('wb') as target:
        while block := src.read(1024*1024):
            target.write(block)
    image = sitk.ReadImage(str(path))
    path.unlink()
    width, height, n = image.GetSize()
    if (width, height) != (WIDTH, HEIGHT) or image.GetPixelID() != sitk.sitkUInt8:
        raise ValueError(f'unexpected image format in {name}')
    fields = {key: image.GetMetaData(key).strip() for key in image.GetMetaDataKeys()
              if key.endswith(('ImageStatus', 'ProbeToTrackerTransform', 'ProbeToTrackerTransformStatus', 'Timestamp'))}
    ids, poses, times, dt, rejected = select_frames(fields, n, start, end)
    pixels = sitk.GetArrayViewFromImage(image)[ids]
    mask = sector_mask(pixels)
    matrices = poses @ pixel_to_probe
    normals = np.cross(matrices[:, :3, 0], matrices[:, :3, 1])
    normal = (normals / np.linalg.norm(normals, axis=1, keepdims=True)).mean(axis=0)
    normal /= np.linalg.norm(normal)
    info = dict(source=name, crc32=f'{archive.getinfo(name).CRC:08x}', source_frames=n,
                start=start, end_exclusive=end, valid_frames=len(ids), excluded=rejected,
                image_indices=ids, pose_indices=[i+DELAY for i in ids],
                delta_s_min_median_max=np.quantile(dt, [0, .5, 1]).tolist(),
                normal_xyz=normal.tolist(), sector_pixels=int(mask.sum()),
                static_nonzero_pixels=int(((pixels[0] > 0) & (np.ptp(pixels, axis=0) == 0)).sum()))
    return Scan(pixels, mask, times, matrices, normal, info)


def grid_planes(ver, par):
    # VolumeReconstructor recomputes its bounding box even with OutputExtent set.
    # Two geometry-only planes define integer 1 mm limits and carry no accepted pixels.
    xyz = (np.concatenate([ver, par]) @ CORNERS)[:, :3, :]
    lo = np.floor(xyz.min(axis=(0, 2))) - 1
    hi = np.ceil(xyz.max(axis=(0, 2))) + 1
    planes = np.repeat(np.eye(4)[None], 2, axis=0)
    planes[:, 0, 0] = (hi[0]-lo[0]) / (WIDTH-1)
    planes[:, 1, 1] = (hi[1]-lo[1]) / (HEIGHT-1)
    planes[:, :3, 3] = lo
    planes[1, 2, 3] = hi[2]
    return planes, lo, tuple(map(int, hi-lo+1))


def write_sequence(path, scan, planes):
    n = len(scan.times)
    lines = ['ObjectType = Image', 'NDims = 3', 'BinaryData = True', 'BinaryDataByteOrderMSB = False',
             'CompressedData = False', f'DimSize = {WIDTH} {HEIGHT} {n+len(planes)}',
             'ElementSpacing = 1 1 1', 'Kinds = domain domain list', 'UltrasoundImageOrientation = MF',
             'UltrasoundImageType = BRIGHTNESS', 'ElementType = MET_FLOAT']
    for i, matrix in enumerate(np.concatenate([scan.matrices, planes])):
        tag = f'Seq_Frame{i:04d}_'
        timestamp = scan.times[i] if i < n else scan.times[-1]+(i-n+1)
        lines.extend([tag+'ImageToTrackerTransform = '+numbers(matrix.ravel()),
                      tag+'ImageToTrackerTransformStatus = OK', tag+'ImageStatus = OK',
                      tag+f'Timestamp = {timestamp:.12f}'])
    with path.open('wb') as f:
        f.write(('\n'.join(lines + ['ElementDataFile = LOCAL', ''])).encode('ascii'))
        frame = np.full(scan.mask.shape, -1, dtype='<f4')
        for pixels in scan.pixels:
            np.copyto(frame, pixels, where=scan.mask)
            f.write(frame)
        frame.fill(-1)
        for _ in planes:
            f.write(frame)


def reconstruct(exe, folder, kind, scan, planes, origin, size, work):
    seq = work/'tracked.mha'
    write_sequence(seq, scan, planes)
    image = folder/f'{kind}.mha'
    weight = folder/f'{kind}_accumulation.mha'
    log = folder/f'{kind}.log'
    cmd = [str(exe), f'--config-file={folder/"plus.xml"}', f'--source-seq-file={seq}',
           f'--output-volume-file={image}', f'--output-volume-accumulation-file={weight}',
           '--image-to-reference-transform=ImageToTracker']
    with log.open('wb') as f:
        subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=work, check=True)
    seq.unlink()
    report = log.read_text(encoding='utf-8', errors='replace')
    match = re.search(r'Number of frames added to the volume:\s*(\d+) out of (\d+)', report)
    version = re.search(r'Software version:\s*(\S+)', report)
    expected = len(scan.times)+len(planes)
    if not version or not match or tuple(map(int, match.groups())) != (expected, expected):
        raise RuntimeError(f'PLUS count or version mismatch, see {log}')
    gray, accum = sitk.ReadImage(str(image)), sitk.ReadImage(str(weight))
    if (not gray.IsSameImageGeometryAs(accum) or gray.GetSize() != size
            or not np.allclose(gray.GetOrigin(), origin, atol=1e-5, rtol=0)
            or gray.GetSpacing() != (1., 1., 1.) or not np.allclose(gray.GetDirection(), np.eye(3).ravel())):
        raise ValueError(f'{kind} unexpected PLUS grid {gray.GetSize()} {gray.GetOrigin()}, expected {size} {origin}')
    values, weights = sitk.GetArrayViewFromImage(gray), sitk.GetArrayViewFromImage(accum)
    support = weights > 0
    if not support.any() or not np.isfinite(weights).all() or weights.min() < 0:
        raise ValueError(f'invalid {kind} accumulation')
    # PLUS float interpolation can undershoot zero for small weights. Keep its raw output.
    if not np.isfinite(values).all() or values.min() < -0.001 or values.max() > 255.001:
        raise ValueError(f'invalid {kind} grayscale range [{values.min()}, {values.max()}]')
    np.savez_compressed(folder/f'{kind}_frames.npz', image_indices=scan.info['image_indices'],
                        timestamps_s=scan.times, image_to_tracker=scan.matrices, sector_yx=scan.mask)
    scan.info.update(volume=image.name, accumulation=weight.name, support_voxels=int(support.sum()),
                     plus_version=version[1], plus_log_frames=expected, geometry_only_frames=len(planes),
                     evidence=f'{kind}_frames.npz')
    return support


def run_pair(archive, calib, exe, output, pair):
    subject, side, trajectory = pair.split('_')
    rows = scans_for_subject(archive, subject)
    folder = output/pair
    folder.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        work = Path(temp)
        ver, par = [read_scan(archive, rows[side+'H', kind, trajectory], calib, work) for kind in ('Ver', 'Par')]
        planes, origin, size = grid_planes(ver.matrices, par.matrices)
        xml = ET.Element('PlusConfiguration', version='2.1')
        ET.SubElement(xml, 'VolumeReconstruction', ImageCoordinateFrame='Image', ReferenceCoordinateFrame='Tracker',
                      OutputSpacing='1 1 1', Interpolation='LINEAR', CompoundingMode='MEAN', Optimization='NONE',
                      FillHoles='OFF', PixelRejectionThreshold='0', NumberOfThreads='1')
        ET.ElementTree(xml).write(folder/'plus.xml', encoding='utf-8', xml_declaration=True)
        masks = [reconstruct(exe, folder, k, s, planes, origin, size, work) for k, s in [('ver', ver), ('par', par)]]
    angle = np.degrees(np.arccos(np.clip(abs(ver.normal @ par.normal), 0, 1)))
    grid = dict(origin_xyz_mm=origin.tolist(), size_xyz=size, spacing_xyz_mm=[1]*3,
                direction=np.eye(3).tolist(), frame='Tracker')
    meta = dict(pair=pair, subject=subject, side=side, trajectory=trajectory, grid=grid,
                plane_angle_deg=float(angle), shared_support_voxels=int(np.count_nonzero(masks[0] & masks[1])),
                ver=ver.info, par=par.info)
    write_json(folder/'pair.json', meta)
    return meta


def contract(calib):
    return {
        'dataset': 'zenodo:7740734', 'source_revision': 'ucl-candi/freehand@'+UCL_REVISION,
        'preprocessing': ['data/prep.py', 'data/utils.py', 'data/calib.py'],
        'raw_files': {ARCHIVE: ZIP_MD5, 'calib_matrix.csv': CALIB_MD5},
        'pair_pattern': '{subject}_{side}_{trajectory}', 'subject': '000..018', 'side': ['L', 'R'],
        'trajectory': ['L', 'C', 'S'], 'first_pair': '000_L_L',
        'paths': {
            'ver': '<pair>/ver.mha', 'par': '<pair>/par.mha',
            'ver_accumulation': '<pair>/ver_accumulation.mha', 'par_accumulation': '<pair>/par_accumulation.mha',
            'metadata': '<pair>/pair.json', 'summary': 'summary.json', 'status': 'status.json',
            'evidence': '<pair>/{ver,par}_frames.npz (image_indices, timestamps_s, image_to_tracker, sector_yx)',
        },
        'ready': 'Read a pair after pair.json appears. Paths here are relative to contract.json. '
                 'Output filenames inside pair.json are relative to its own folder.',
        'frame': 'Tracker', 'units': 'mm', 'calibration': calib,
        'physical_coordinates': 'Tracker XYZ, no anatomical conversion or recentering. Shared grid within each pair, '
                                'identity direction, 1 mm spacing. Offset is the centre of voxel (0,0,0). '
                                'SimpleITK indices xyz, NumPy arrays zyx.',
        'transform': 'Tracker_mm = ProbeToTracker[i+4] @ ImageMmToProbe @ PixelToMm @ [column,row,0,1]T. '
                     'Zero-based native 640x480 raster, no resize.',
        'time': 'From raw MHA, use valid_frames.csv images [start,end) with pose four indices later exactly once. '
                'Nominal 0.2 s per UCL data/prep.py and data/utils.py. See delta_s_min_median_max.',
        'sector_mask': 'Estimated per sweep as largest 4-connected area of pixels varying across retained images. '
                       'Excludes constant padding and overlays. May omit static tissue or include moving overlays. '
                       'Zeros inside the estimated sector are retained.',
        'support': 'Per-direction PLUS accumulation > 0 (LINEAR, MEAN, no hole filling), includes interpolation support.',
        'grayscale': 'Raw float PLUS output, no clipping. Up to 0.001 numerical overshoot allowed at both limits. '
                     'Exported weights are quantized. Some nonzero gray voxels have zero exported weight.',
        'grid_limits': 'Two bounds-only planes contain only -1, rejected by PixelRejectionThreshold=0. '
                       'PLUS log count includes them. valid_frames excludes them.',
        'plane_angle_deg': 'Acute angle between direction-wise mean unit normals of retained planes.',
        'scope': 'No correction for arm or tracker motion between scans.',
    }


def summary(output, pairs, records, failures):
    by_trajectory = {}
    for t in 'LCS':
        scans = [row for row in records if row['trajectory'] == t]
        by_trajectory[t] = dict(pairs=len(scans), ver_frames=sum(x['ver_frames'] for x in scans),
                                par_frames=sum(x['par_frames'] for x in scans))
    result = dict(zip_md5=ZIP_MD5, calib_md5=CALIB_MD5, requested=len(pairs),
                  ready=len(records), by_trajectory=by_trajectory, failures=failures,
                  excluded_frames=sum(r['excluded_frames'] for r in records),
                  no_overlap=[r['pair'] for r in records if not r['shared_support_voxels']], pairs=records)
    write_json(output/'summary.json', result)
    return result


def pair_ids(trajectories):
    return [f'{i:03d}_{side}_{t}' for t in 'LCS' if t in trajectories for i in range(19) for side in 'LR']


def completed_pair(archive, folder):
    meta = json.loads((folder/'pair.json').read_text(encoding='utf-8'))
    subject, side, trajectory = folder.name.split('_')
    rows = scans_for_subject(archive, subject)
    for kind in ('Ver', 'Par'):
        info = meta[kind.lower()]
        name, start, end = rows[side+'H', kind, trajectory]
        if (meta['pair'] != folder.name or name != info['source'] or (start, end) != (info['start'], info['end_exclusive'])
                or info['crc32'] != f'{archive.getinfo(name).CRC:08x}'):
            raise ValueError(f'source mismatch for {folder.name}/{kind}')
        for field in ('volume', 'accumulation', 'evidence'):
            if not (folder/info[field]).is_file():
                raise FileNotFoundError(folder/info[field])
    return meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', required=True, type=Path, help='directory with the original ZIP and calib_matrix.csv')
    parser.add_argument('--plus', required=True, type=Path, help='VolumeReconstructor.exe')
    parser.add_argument('--out', required=True, type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--pair', choices=pair_ids('LCS'), metavar='000_L_L')
    group.add_argument('--trajectories', nargs='+', choices=list('LCS'), default=['L', 'C', 'S'])
    parser.add_argument('--resume', action='store_true', help='reuse completed pairs from this run')
    args = parser.parse_args()
    output, exe = args.out.resolve(), args.plus.resolve(strict=True)
    data = args.data/ARCHIVE
    pairs = [args.pair] if args.pair else pair_ids(args.trajectories)
    calib, params = calibration(args.data/'calib_matrix.csv')
    verify(data, ZIP_MD5)
    output.mkdir(parents=True, exist_ok=True)
    if not args.resume and any((output/key/'pair.json').exists() for key in pairs):
        parser.error('use a new output directory or --resume to reuse existing pairs')
    write_json(output/'contract.json', contract(params))
    failures = {}
    records = []
    with zipfile.ZipFile(data) as archive:
        for key in pairs:
            folder = output/key
            try:
                if args.resume and (folder/'pair.json').is_file():
                    meta = completed_pair(archive, folder)
                else:
                    meta = run_pair(archive, calib, exe, output, key)
                records.append(dict(pair=key, metadata=f'{key}/pair.json', trajectory=meta['trajectory'],
                                    ver_frames=meta['ver']['valid_frames'], par_frames=meta['par']['valid_frames'],
                                    excluded_frames=sum(len(meta[k]['excluded']) for k in ('ver', 'par')),
                                    plane_angle_deg=meta['plane_angle_deg'],
                                    shared_support_voxels=meta['shared_support_voxels']))
            except (KeyError, ValueError, OSError, RuntimeError, subprocess.CalledProcessError) as exc:
                failures[key] = str(exc)
                print(key, exc, flush=True)
            result = summary(output, pairs, records, failures)
            complete = result['ready']+len(failures) == len(pairs)
            stage = 'reconstructing' if not complete else 'partial' if failures else 'complete'
            write_json(output/'status.json', dict(
                updated=datetime.now().astimezone().isoformat(timespec='seconds'), stage=stage,
                zip_bytes=data.stat().st_size, total_bytes=data.stat().st_size, percent=100,
                zip_md5_verified=True, calib_md5_verified=True, first_pair=pairs[0],
                first_ready=(output/pairs[0]/'pair.json').exists() and pairs[0] not in failures,
                pairs_ready=result['ready'], L_ready=result['by_trajectory']['L']['pairs'],
                target=len(pairs), failures=len(failures)))
    print(result['by_trajectory'], 'failed', len(failures), 'no overlap', result['no_overlap'])
    return int(bool(failures))


if __name__ == '__main__':
    raise SystemExit(main())
