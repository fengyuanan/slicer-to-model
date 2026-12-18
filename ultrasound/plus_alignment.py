"""Cross-direction UCL comparison in the native tracker frame (1 mm)."""
import argparse
import csv
from itertools import product
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from scipy import ndimage as ndi

from core.io import read_json, write_json


RADIUS = 8
MIN_SAMPLES = 500


def read_pair(folder):
    reference = None
    arrays = []
    for stem in ('ver', 'par', 'ver_accumulation', 'par_accumulation'):
        image = sitk.ReadImage(str(folder / (stem + '.mha')))
        if reference is None:
            reference = image
        if (image.GetSize() != reference.GetSize() or not np.allclose(image.GetSpacing(), (1, 1, 1))
                or not np.allclose(image.GetOrigin(), reference.GetOrigin(), rtol=0, atol=1e-5)
                or not np.allclose(image.GetDirection(), np.eye(3).ravel())):
            raise ValueError(f'{folder}: inconsistent 1 mm tracker grid: {stem}')
        array = sitk.GetArrayFromImage(image)
        weights = 'accumulation' in stem
        # PLUS 的浮点灰度允许与重建入口相同的微小舍入偏差；权重仍须非负。
        invalid = array.min() < 0 if weights else (array.min() < -0.001 or array.max() > 255.001)
        if invalid or not np.isfinite(array).all():
            raise ValueError(f'{folder}: invalid values: {stem}')
        arrays.append(array > 0 if weights else array.astype(np.float32))
    return reference, *arrays


def ncc(a, b):
    a = a - a.mean()
    b = b - b.mean()
    denom = np.sqrt(np.sum(a*a) * np.sum(b*b))
    return float(np.sum(a*b) / denom) if denom > 0 else None


def find_offset(ver, par, support, coords):
    # 固定较薄的 Par；从 Ver 体中寻找同位置附近的最佳采样偏移。
    if len(coords) > 4096:
        coords = coords[np.random.default_rng(0).choice(len(coords), 4096, replace=False)]
    y = par[tuple(coords.T)]
    shape = np.asarray(ver.shape)
    best = None
    score = -np.inf

    def search(steps):
        nonlocal best, score
        for delta in steps:
            if sum(x*x for x in delta) > RADIUS**2:
                continue
            p = coords + delta
            inside = ((p >= 0) & (p < shape)).all(axis=1)
            idx = np.flatnonzero(inside)
            idx = idx[support[tuple(p[idx].T)]]
            if len(idx) < 0.8 * len(y):
                continue
            val = ncc(ver[tuple(p[idx].T)], y[idx])
            if val is not None and val > score:
                score, best = val, np.array(delta)

    search(product(range(-RADIUS, RADIUS+1, 2), repeat=3))
    if best is not None:
        search(product(*(range(c-1, c+2) for c in best)))
    return best


def evaluate(ver, par, vs, ps):
    overlap = vs & ps
    row = dict(ver_voxels=int(vs.sum()), par_voxels=int(ps.sum()), overlap_voxels=int(overlap.sum()),
               landmark_pairs=0, landmark_rms_mm=None, landmark_max_mm=None)
    if not overlap.any():
        return dict(row, status='no_overlap')
    # 支撑区取自 PLUS 权重；再剔除局部全黑的扇区背景。
    roi = ndi.find_objects(overlap.astype(np.uint8))[0]
    roi = tuple(slice(max(0, r.start - 1), r.stop + 1) for r in roi)
    signal = overlap[roi] & (ndi.maximum_filter(np.where(ps[roi], par[roi], 0), 3) > 0)
    signal &= ndi.maximum_filter(np.where(vs[roi], ver[roi], 0), 3) > 0
    coords = np.argwhere(signal) + [r.start for r in roi]
    if len(coords) < 2 * MIN_SAMPLES:
        return dict(row, status='too_little_signal')
    axis = int(np.argmax(np.ptp(coords, axis=0)))
    mid = np.median(coords[:, axis])
    # 限制搜索半径，分区之间留空，使两区的候选采样位置也不交叉。
    fit = coords[coords[:, axis] < mid - RADIUS - 1]
    test = coords[coords[:, axis] > mid + RADIUS + 1]
    row.update(split_axis='ZYX'[axis], fit_voxels=len(fit), holdout_voxels=len(test))
    if min(len(fit), len(test)) < MIN_SAMPLES:
        return dict(row, status='insufficient_split')
    shift = find_offset(ver, par, vs, fit)
    if shift is None:
        return dict(row, status='no_fit_contrast')
    shifted = test + shift
    ok = ((shifted >= 0) & (shifted < ver.shape)).all(axis=1)
    ok[ok] = vs[tuple(shifted[ok].T)]
    row['evaluated_voxels'] = int(ok.sum())
    if ok.sum() < max(MIN_SAMPLES, 0.8 * len(test)):
        return dict(row, status='insufficient_common_test')
    x = ver[tuple(test[ok].T)]
    y = par[tuple(test[ok].T)]
    z = ver[tuple(shifted[ok].T)]
    before, after = ncc(x, y), ncc(z, y)
    if before is None or after is None:
        return dict(row, status='no_test_contrast')
    # 锁定配准与留出区评分后，再独立估计另一半的最优位移，仅诊断空间一致性。
    local = find_offset(ver, par, vs, test)
    if local is not None:
        row.update(test_dx_mm=int(local[2]), test_dy_mm=int(local[1]), test_dz_mm=int(local[0]),
                   split_difference_mm=float(np.linalg.norm(local - shift)))
    row.update(status='evaluated', dx_mm=int(shift[2]), dy_mm=int(shift[1]), dz_mm=int(shift[0]),
               correction_mm=float(np.linalg.norm(shift)), ncc_before=before, ncc_after=after,
               mae_before=float(np.abs(x-y).mean()), mae_after=float(np.abs(z-y).mean()),
               rmse_before=float(np.sqrt(np.mean((x-y)**2))), rmse_after=float(np.sqrt(np.mean((z-y)**2))))
    return row


def summarize(rows):
    valid = [r for r in rows if r['status'] == 'evaluated']
    result = dict(pairs=len(rows), evaluated=len(valid), excluded=len(rows)-len(valid),
                  independent_landmark_pairs=0, landmark_rms_mm=None, landmark_max_mm=None)
    if valid:
        for key in ('ncc_before', 'ncc_after', 'mae_before', 'mae_after', 'rmse_before', 'rmse_after',
                    'correction_mm', 'plane_angle_deg'):
            values = [r[key] for r in valid]
            result[key] = dict(mean=float(np.mean(values)), median=float(np.median(values)),
                               maximum=float(max(values)))
        result['mae_improved'] = sum(r['mae_after'] < r['mae_before'] for r in valid)
        result['mae_worse'] = sum(r['mae_after'] > r['mae_before'] for r in valid)
        result['ncc_improved'] = sum(r['ncc_after'] > r['ncc_before'] for r in valid)
        result['near_search_limit'] = sum(r['correction_mm'] >= RADIUS-1 for r in valid)
        diff = [r['split_difference_mm'] for r in valid if 'split_difference_mm' in r]
        if diff:
            result['split_difference_mm'] = dict(pairs=len(diff), median=float(np.median(diff)),
                                                rms=float(np.sqrt(np.mean(np.square(diff)))), maximum=max(diff))
    return result


def evaluate_pair(folder):
    info = read_json(folder / 'pair.json')
    ref, ver, par, vs, ps = read_pair(folder)
    if (info['pair'] != folder.name or info['grid']['frame'] != 'Tracker'
            or list(ref.GetSize()) != info['grid']['size_xyz']
            or not np.allclose(ref.GetOrigin(), info['grid']['origin_xyz_mm'], rtol=0, atol=1e-5)):
        raise ValueError(f'{folder}: inconsistent pair or physical origin')
    row = dict(pair=folder.name, trajectory=folder.name.split('_')[-1],
               plane_angle_deg=info['plane_angle_deg'])
    row.update(evaluate(ver, par, vs, ps))
    if row['overlap_voxels'] != info['shared_support_voxels']:
        raise ValueError(f'{folder}: support mismatch')
    for key in ('ver', 'par'):
        scan = info[key]
        if (scan['valid_frames'] + scan['geometry_only_frames'] != scan['plus_log_frames']
                or row[key+'_voxels'] != scan['support_voxels']):
            raise ValueError(f'{folder}: {key} frames or support mismatch')
        row[key+'_frames'] = scan['valid_frames']
    return row


def write_report(rows, source, out):
    rows = sorted(rows, key=lambda r: r['pair'])
    if not rows:
        raise ValueError('No completed pairs')
    with (out/'alignment.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)
    groups = {k: summarize([r for r in rows if r['trajectory'] == k]) for k in 'LCS'}
    write_json(out/'alignment.json', dict(
        source=str(source.resolve()), all_pairs=summarize(rows), by_trajectory=groups, rows=rows,
        method='Par fixed. Ver sampled at point + dXYZ mm. Integer translation, NCC, radius 8 mm. '
               'Low-coordinate half for fitting and high half for validation along longest tracker extent. '
               '9 mm buffer on each side. Before and after compared on identical supported test voxels. '
               'Equal weight per pair. Split difference is disagreement between two separately fitted offsets, '
               'not a landmark error. No independent landmark or absolute error available.'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path('outputs/ultrasound/plus-b2-ucl'))
    parser.add_argument('--out', type=Path, default=Path('outputs/ultrasound/main-b1-b2'))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    rows = []
    for folder in sorted(p.parent for p in args.source.glob('*/pair.json')):
        row = evaluate_pair(folder)
        rows.append(row)
        print(folder.name, row['status'], row.get('mae_before'), row.get('mae_after'), flush=True)
    write_report(rows, args.source, args.out)


if __name__ == '__main__':
    main()
