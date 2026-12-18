"""Native-grid SegThy evaluation; no model fitting or label-guided registration."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from scipy.ndimage import binary_erosion
from scipy.spatial import cKDTree

from core.metrics import volume_metrics
from .segthy_baseline import cases, rows


def write_csv(path, data):
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)


def surface(mask, spacing):
    # Same 6-connected surface as core.metrics. Avoid a whole-volume float64 EDT.
    edge = mask & ~binary_erosion(mask)
    return np.argwhere(edge) * np.asarray(spacing)[::-1]


def distances(a, b):
    d = cKDTree(b).query(a, workers=4)[0]
    return float(np.percentile(d, 95))


def scores(pred, ref, spacing):
    n, m = int(pred.sum()), int(ref.sum())
    i = int(np.count_nonzero(pred & ref))
    metric = volume_metrics(n, m, i, np.prod(spacing))
    ab = ba = hd = None
    if m and n:
        a, b = surface(pred, spacing), surface(ref, spacing)
        ab, ba = distances(a, b), distances(b, a)
        hd = max(ab, ba)
    return dict(dice=metric['dice'], iou=metric['iou'], hd95_mm=hd, pred_voxels=n, manual_voxels=m,
                intersection=i, pred_to_manual95_mm=ab, manual_to_pred95_mm=ba)


def summary(data, keys):
    groups = defaultdict(list)
    for r in data:
        groups[tuple(r[k] for k in keys)].append(r)
    result = []
    for key, items in sorted(groups.items()):
        record = dict(zip(keys, key))
        record['people'] = len({i['volunteer'] for i in items})
        record['lobes'] = sum(i.get('lobes', 1) for i in items)
        record['missing_hd95'] = sum(i.get('missing_hd95', int(i['hd95_mm'] is None)) for i in items)
        for col in ['dice', 'iou', 'hd95_mm']:
            vals = [i[col] for i in items if i[col] is not None]
            record[col] = float(np.mean(vals)) if vals else None
        result.append(record)
    return result


def read_header(file):
    reader = sitk.ImageFileReader()
    reader.SetFileName(str(file))
    reader.ReadImageInformation()
    return reader


def same_grid(a, b):
    return a.GetSize() == b.GetSize() and all(
        np.allclose(f, g, rtol=0, atol=1e-4) for f, g in (
            (a.GetSpacing(), b.GetSpacing()), (a.GetOrigin(), b.GetOrigin()), (a.GetDirection(), b.GetDirection())))


def published(data, row, link, regular, im):
    if link['manual'] != row['image'] or link['regular'] != row['related_image'] or regular['volunteer'] != row['volunteer']:
        raise ValueError('Incorrect crosswalk: '+row['key'])
    if not link['status'].startswith('similar_volume') or float(link['pearson_r']) < .9:
        return None, 'unresolved_view'
    if link['grid_matches'] != 'True' or not same_grid(im, read_header(data/link['regular'])):
        return None, 'manual_regular_grid_mismatch'
    if regular['status'] != 'alternate_export' or regular['label_state'] == 'filename_review':
        return None, 'filename_review'
    # Published mask axes differ from the scan. Resample using NIfTI origin/direction/spacing.
    q = sitk.ReadImage(str(data/regular['label_candidate']))
    arr = sitk.GetArrayViewFromImage(q)
    if not np.all((arr == 0) | (arr == 1)):
        raise ValueError('QuickNAT is not binary: '+row['key'])
    return sitk.Resample(q, im, sitk.Transform(), sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8), ''


def run(data, out):
    records = cases(data)
    inventory = rows(data/'splits/inventory.csv')
    links = {i['manual']: i for i in rows(data/'splits/manual_crosswalk.csv')}
    regular = {i['image']: i for i in inventory if i['source'] == 'model_prediction'}
    train = set(json.loads((out/'baseline/fit.json').read_text(encoding='utf8'))['train'])
    if train != {r['key'] for r in records if r['split'] == 'train'}:
        raise ValueError('Unexpected training membership')
    excluded = [dict(method='all', image=r['manual'], reason=r['reason']) for r in rows(data/'splits/quarantine.csv')]
    (out/'quicknat').mkdir(exist_ok=True)
    results = []
    for r in sorted(records, key=lambda row: (['test', 'validation', 'train'].index(row['split']), row['key'])):
        im = sitk.ReadImage(str(data/r['image']))
        label = sitk.ReadImage(str(data/r['label']))
        if not same_grid(im, label):
            raise ValueError('Manual geometry: '+r['key'])
        ref = sitk.GetArrayFromImage(label) == 1
        del label
        link = links[r['image']]
        reg = regular[link['regular']]
        for method in ['baseline', 'quicknat']:
            file = out/method/(r['key']+'.nii.gz')
            if method == 'baseline':
                if r['key'] in train:
                    continue
                mask = sitk.ReadImage(str(file))
                if not same_grid(im, mask):
                    raise ValueError('Prediction geometry: '+r['key'])
            else:
                mask, reason = published(data, r, link, reg, im)
                if reason:
                    excluded.append(dict(method=method, image=r['image'], reason=reason))
                    continue
                sitk.WriteImage(mask, str(file), True)
            metric = scores(sitk.GetArrayViewFromImage(mask) == 1, ref, im.GetSpacing())
            result = dict(method=method, split=r['split'], volunteer=r['volunteer'], side=r['side'], key=r['key'],
                          **metric, image=r['image'], manual=r['label'], prediction=file.relative_to(out).as_posix(),
                          published=reg['label_candidate'] if method == 'quicknat' else '',
                          paired_r=link['pearson_r'] if method == 'quicknat' else '',
                          spacing_xyz_mm=' '.join(map(str, im.GetSpacing())))
            results.append(result)
            print(method, r['key'], *(round(metric[k], 5) if metric[k] is not None else '-' for k in ('dice','iou','hd95_mm')), flush=True)
            del mask
        del im, ref
    people = summary(results, ['method', 'split', 'volunteer'])
    stats = summary(people, ['method', 'split'])
    for name, items in [('lobes', results), ('people', people), ('summary', stats), ('excluded', excluded)]:
        write_csv(out/(name+'.csv'), items)
    (out/'scores.json').write_text(json.dumps(dict(lobes=results, people=people, summary=stats, excluded=excluded),
                                              indent=2, allow_nan=False), encoding='utf8')
    print(stats)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    run(args.data, args.out)
