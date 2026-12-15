"""从冻结的原帧及同源的二维预测制作离线复核页。"""
import csv
import json
from pathlib import Path

import h5py
import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion

from core.io import digest, read_json, write_json
from .openhrf import read_sweep
from .probability import matching_probability


def save_review_image(path, image, mask):
    Image.fromarray(image).save(path)
    if mask is None:
        return None
    count = int(mask.sum())
    if count:
        overlay = np.zeros((*mask.shape, 4), dtype=np.uint8)
        overlay[mask & ~binary_erosion(mask, iterations=2)] = [255, 177, 63, 255]
        Image.fromarray(overlay).save(path.with_name(path.stem + '_outline.png'))
    return count


def build_review(selection, directory, predictions, out):
    plan = read_json(selection)
    out.mkdir(parents=True, exist_ok=False)
    groups, rows = [], []
    for item in plan['inputs']:
        path = directory / item['file']
        key = item['source_sha256'], item['sweep_id']
        frames = [r for r in plan['frames'] if (r['source_sha256'], r['sweep_id']) == key]
        folder = out / f'{path.stem}_s{key[1]}'
        folder.mkdir()
        pred = predictions / path.stem / 'predictions.h5'
        with h5py.File(path, 'r') as file, h5py.File(pred, 'r') as source:
            sweep = read_sweep(file, key[1], 0, None)
            sha = sweep.metadata['source_sha256'] or digest(path)
            g = sweep.geometry
            if (sha != key[0] or sweep.ids.tolist() != [f['frame_id'] for f in frames]
                    or list(g.shape) != item['shape_yx'] or g.first_row != item['first_valid_row']):
                raise ValueError(f'{path.name} 与选帧清单来源或几何不一致')
            probs = matching_probability(source, 'source_sha256', sha, key[1], g.shape, g.first_row)
            if source.attrs['label'] != 'nodule' or not np.array_equal(source['frame_id'][:], sweep.ids):
                raise ValueError(f'{path.name} 的结节预测与原始帧顺序不同')
            threshold = float(source.attrs['threshold'])
            group = dict(file=path.name, source_sha256=sha, sweep_id=key[1], first_valid_row=g.first_row,
                         shape_yx=g.shape, threshold=threshold, weights_sha256=str(source.attrs['weights_sha256']),
                         model=str(source.attrs['source']), prediction_sha256=digest(pred), frames=[])
            for start, batch in sweep.batches():
                for i, gray in enumerate(batch, start):
                    row = frames[i]
                    fid = row['frame_id']
                    mask = probs[i] >= threshold
                    mask[:g.first_row] = False
                    image = folder / f'{fid}.png'
                    count = save_review_image(image, gray, mask)
                    entry = dict(frame_id=fid, split=row['split'], pixels=count, image=image.relative_to(out).as_posix())
                    rows.append(dict(file=path.name, source_sha256=sha, sweep_id=key[1], **entry,
                                     exclusion_reason=row['exclusion_reason'], threshold=threshold,
                                     label_state='unreviewed', validation_status='unreviewed_model_prediction'))
                    group['frames'].append(entry)
            group['candidates'] = sum(f['pixels'] > 0 for f in group['frames'])
            groups.append(group)
            print(path.name, len(frames), group['candidates'])
    if len(rows) != plan['total']:
        raise ValueError('复核页需要去重后的整段选帧清单')
    return write_review(out, rows, dict(selection_sha256=digest(selection), groups=groups))


def write_review(out, rows, data):
    with (out / 'frames.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json(out / 'review.json', data)
    template = Path(__file__).with_name('review.html').read_text(encoding='utf-8')
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False).replace('<', r'\u003c')
    (out / 'index.html').write_text(template.replace('/*REVIEW_DATA*/', payload), encoding='utf-8')
    return out / 'index.html'
