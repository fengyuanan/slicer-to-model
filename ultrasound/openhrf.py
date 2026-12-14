from collections.abc import Callable, Iterator
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import h5py
import numpy as np

from .geometry import ImageGeometry, frame_times, synchronize


REVISION = '28f60de570f7faba418cc97920d01141ad6258a7'
DATASET = 'https://huggingface.co/datasets/nvidia/Open-H-RF'
TRACK = 'tracks/track_0/'
IMAGE = TRACK + 'data/image/'
SCAN = TRACK + 'scan/'
POSE = 'metadata/probe_pose/'
SMALLEST = 'tumunich/data/thyroid_phantom/transverse_scan_2.hdf5'


def read_rows(dataset, start=0, stop=None):
    if dataset.ndim == 0:
        return dataset[()]
    stop = dataset.shape[0] if stop is None else stop
    plist = dataset.id.get_create_plist()
    filters = [plist.get_filter(i)[0] for i in range(plist.get_nfilters())]
    if filters != [32001] or h5py.h5z.filter_avail(32001):
        return dataset[start:stop]

    # 官方文件用 Blosc1；已有的 blosc2 可以直接解码所请求的 HDF5 块。
    import blosc2
    chunks = dataset.chunks
    shape = dataset.shape
    result = np.empty((stop - start, *shape[1:]), dtype=dataset.dtype)
    axes = [range(start // chunks[0] * chunks[0], stop, chunks[0])]
    axes.extend(range(0, size, step) for size, step in zip(shape[1:], chunks[1:]))
    for origin in product(*axes):
        mask, buf = dataset.id.read_direct_chunk(origin)
        raw = buf if mask & 1 else blosc2.decompress(buf)
        block = np.frombuffer(raw, dataset.dtype).reshape(chunks)
        a, b = max(start, origin[0]), min(stop, origin[0] + chunks[0])
        tail = tuple(slice(x, min(x + n, size)) for x, n, size in zip(origin[1:], chunks[1:], shape[1:]))
        subset = tuple(slice(0, s.stop - s.start) for s in tail)
        result[(slice(a-start, b-start), *tail)] = block[(slice(a-origin[0], b-origin[0]), *subset)]
    return result


@dataclass
class Sweep:
    ids: np.ndarray
    sweep_id: int
    times: np.ndarray
    geometry: ImageGeometry
    end_poses: np.ndarray
    reasons: np.ndarray
    batches: Callable[[], Iterator[tuple[int, np.ndarray]]]
    metadata: dict


def sweep_span(sweeps, sweep_id, start, count):
    which = np.flatnonzero(sweeps == sweep_id)
    if not len(which) or not 0 <= start < len(which) or (count is not None and count < 1):
        raise ValueError(f'sweep {sweep_id} 可用 {len(which)} 帧，请检查起始帧和数量')
    if np.any(np.diff(which) != 1):
        raise ValueError(f'sweep {sweep_id} 在文件中不连续')
    lo = int(which[start])
    end = int(which[-1]) + 1
    return lo, min(end, lo + count) if count else end


def schema(file):
    keys = [IMAGE+'values', IMAGE+'coordinates', POSE+'timestamps', POSE+'translation', POSE+'rotation',
            POSE+'rotation_representation', POSE+'start_time_offset', 'custom/sweep_index',
            SCAN+'time_to_next_transmit', SCAN+'initial_times', SCAN+'sound_speed', TRACK+'data/raw_data']
    result = {}
    for key in keys:
        if key in file:
            d = file[key]
            plist = d.id.get_create_plist()
            result[key] = dict(shape=d.shape, dtype=str(d.dtype), chunks=d.chunks,
                               filter_ids=[plist.get_filter(i)[0] for i in range(plist.get_nfilters())],
                               attributes={a: str(v) for a, v in d.attrs.items()})
    return result


def read_sweep(file, sweep_id, start, count, max_gap_s=None):
    sweeps = read_rows(file['custom/sweep_index'])
    lo, hi = sweep_span(sweeps, sweep_id, start, count)
    source_first = int(file.attrs.get('source_first_frame', 0))
    times = frame_times(read_rows(file[SCAN+'time_to_next_transmit'])) + file.attrs.get('frame_time_origin_s', 0.0)
    pose_times = read_rows(file[POSE+'timestamps']).astype(float) + float(file[POSE+'start_time_offset'][()])
    if file[POSE+'rotation_representation'].asstr()[()] != 'quaternion_xyzw':
        raise ValueError('TUM 适配器需要 xyzw 四元数')
    poses, reasons, max_gap = synchronize(times[lo:hi], pose_times, read_rows(file[POSE+'translation']),
                                         read_rows(file[POSE+'rotation']), max_gap_s)
    good_clock = np.r_[True, np.diff(times) > 0] & np.isfinite(times)
    reasons[~good_clock[lo:hi]] = 'invalid_frame_time'
    poses[reasons != 'ok'] = np.nan
    depth = float(read_rows(file[SCAN+'initial_times'])[0]) * float(file[SCAN+'sound_speed'][()]) / 2
    geometry = ImageGeometry.from_coordinates(read_rows(file[IMAGE+'coordinates']), depth)
    values = file[IMAGE+'values']

    def batches():
        step = min(values.chunks[0], 71) if values.chunks else 16
        i = lo
        while i < hi:
            end = min(hi, (i // step + 1) * step)
            yield i - lo, read_rows(values, i, end)
            i = end

    annotations = {k: file['metadata/annotations/'+k].asstr()[()] for k in ('anatomy', 'view')
                   if 'metadata/annotations/'+k in file}
    import json
    metadata = dict(original_file_frames=int(file.attrs.get('source_frames', len(sweeps))),
                    original_schema=json.loads(file.attrs['source_schema']) if 'source_schema' in file.attrs else None,
                    kind='Open-H-RF TUM vendor B-mode', intensity_use='qualitative', license='CC BY 4.0',
                    file=Path(file.filename).name, source_url=str(file.attrs.get('source_url', DATASET)),
                    revision=file.attrs.get('source_revision'), source_sha256=file.attrs.get('source_sha256'),
                    input_schema=schema(file), file_frames=len(sweeps),
                    sweeps={str(int(k)): int(n) for k, n in zip(*np.unique(sweeps, return_counts=True))},
                    file_annotations=annotations, missing_fields=['metadata/annotations/'+k for k in ('anatomy','view') if k not in annotations],
                    pose_time_range_s=[float(pose_times[0]), float(pose_times[-1])], pose_samples=len(pose_times),
                    max_pose_gap_s=max_gap, pose_median_interval_s=float(np.median(np.diff(pose_times))),
                    pose_start_offset_s=float(file[POSE+'start_time_offset'][()]), start_depth_mm=depth*1000,
                    frame_clock='first transmit, cumsum of all preceding per-frame transmit intervals',
                    pose_clock='timestamps + start_time_offset, seconds from source acquisition start')
    return Sweep(np.arange(lo, hi) + source_first, sweep_id, times[lo:hi], geometry, poses, reasons, batches, metadata)
