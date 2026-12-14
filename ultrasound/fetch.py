"""从固定版本的官方文件读取一个 sweep 的 B-mode，保留原始帧编号和时间零点。"""
import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import fsspec
import h5py
import requests

from .geometry import frame_times
from .openhrf import DATASET, IMAGE, POSE, REVISION, SCAN, SMALLEST, read_rows, schema, sweep_span


def fetch_sample(path, sweep_id, start, count):
    if path.exists():
        raise FileExistsError(path)
    url = f'{DATASET}/resolve/{REVISION}/{SMALLEST}'
    # 不带 Range 获取跳转，允许在同一签名 URL 上随机读取不同 HDF5 块。
    with requests.get(url, stream=True, allow_redirects=False, timeout=20) as response:
        response.raise_for_status()
        signed_url = response.headers['Location']
        size = int(response.headers['X-Linked-Size'])
        sha = response.headers['X-Linked-Etag'].strip('"')
    http = fsspec.filesystem('http', client_kwargs={'trust_env': True})
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix='.h5', delete=False) as temp:
        temp_path = Path(temp.name)
    try:
        with http.open(signed_url, 'rb', size=size, block_size=1024**2, cache_type='blockcache',
                       cache_options={'maxblocks': 64}) as stream, h5py.File(stream, 'r') as src, h5py.File(temp_path, 'w') as dst:
            sweeps = read_rows(src['custom/sweep_index'])
            lo, hi = sweep_span(sweeps, sweep_id, start, count)
            intervals = read_rows(src[SCAN+'time_to_next_transmit'])
            dst.attrs.update(dict(source_url=url, source_revision=REVISION, source_sha256=sha,
                                  source_size_bytes=size, source_first_frame=lo, source_frames=len(sweeps),
                                  frame_time_origin_s=frame_times(intervals)[lo], source_schema=json.dumps(schema(src))))
            keys = [IMAGE+'coordinates', IMAGE+'description', POSE+'rotation', POSE+'translation', POSE+'timestamps',
                    POSE+'rotation_representation', POSE+'start_time_offset', SCAN+'initial_times', SCAN+'sound_speed',
                    'metadata/credit', 'metadata/annotations/anatomy', 'metadata/annotations/view']
            for key in keys:
                if key in src:
                    item = dst.create_dataset(key, data=read_rows(src[key]))
                    item.attrs.update(src[key].attrs)
            for key, values in [('custom/sweep_index', sweeps[lo:hi]), (SCAN+'time_to_next_transmit', intervals[lo:hi])]:
                dst.create_dataset(key, data=values).attrs.update(src[key].attrs)
            images = src[IMAGE+'values']
            stored = dst.create_dataset(IMAGE+'values', (hi-lo, *images.shape[1:]), dtype=images.dtype,
                                        chunks=(1, *images.shape[1:]), compression='lzf')
            stored.attrs.update(images.attrs)
            i = lo
            while i < hi:
                end = min(hi, (i // images.chunks[0] + 1) * images.chunks[0])
                stored[i-lo:end-lo] = read_rows(images, i, end)
                print(f'{end-lo}/{hi-lo} B-mode frames', flush=True)
                i = end
        temp_path.rename(path)
    finally:
        temp_path.unlink(missing_ok=True)
    print(path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--sweep', type=int, default=0)
    parser.add_argument('--start', type=int, default=0, help='sweep 内起始帧，0 起算')
    parser.add_argument('--count', type=int, help='默认导出该段的剩余全部帧')
    args = parser.parse_args()
    fetch_sample(args.output, args.sweep, args.start, args.count)
