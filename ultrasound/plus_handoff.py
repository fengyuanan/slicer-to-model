"""Read-only audit of the four-sweep frame selection handed to PLUS."""

import argparse
import csv
from collections import Counter
from pathlib import Path

import h5py
import numpy as np

from core.io import digest, read_json, write_json
from .openhrf import read_sweep


def frame_key(row):
    return row['source_sha256'], int(row['sweep_id']), int(row['frame_id'])


def check_selection(manifest):
    """检查冻结选帧内部一致性，返回逐段记录，拒绝留出和无效位姿泄漏。"""
    inputs = manifest['inputs']
    frames = manifest['frames']
    if len(inputs) != 4 or len({(r['source_sha256'], r['sweep_id']) for r in inputs}) != 4:
        raise ValueError('交接需要四个不同来源扫查')
    keys = [frame_key(row) for row in frames]
    if len(set(keys)) != len(keys):
        raise ValueError('源帧联合标识重复')
    groups, order = [], []
    cursor = 0
    for source in inputs:
        if source['angle_deg'] != 0:
            raise ValueError('交接仅接受冻结的 0° 扫查')
        rows = [r for r in frames if frame_key(r)[:2] == (source['source_sha256'], source['sweep_id'])]
        if not rows or any(r['file'] != source['file'] or r['angle_deg'] != 0 for r in rows):
            raise ValueError('逐帧文件、角度或来源与输入不符')
        ids = np.array([r['frame_id'] for r in rows])
        if not np.all(np.diff(ids) > 0):
            raise ValueError('段内原始帧号必须递增')
        valid = [r for r in rows if r['exclusion_reason'] is None]
        if not valid:
            raise ValueError('扫查没有有效位姿帧')
        holdout = valid[(len(valid)-1)//2]['frame_id']
        for row in rows:
            split = ('excluded' if row['exclusion_reason'] is not None else
                     'holdout' if row['frame_id'] == holdout else 'candidate')
            expected_order = cursor if split == 'candidate' else None
            if row['split'] != split or row['candidate_order'] != expected_order:
                raise ValueError(f'留出、无效位姿或候选顺序泄漏：{frame_key(row)}')
            cursor += int(split == 'candidate')
            order.append(frame_key(row))
        summary = dict(source_sha256=source['source_sha256'], sweep_id=source['sweep_id'], total=len(rows),
                       valid_pose=len(valid), holdout_frame_id=holdout, candidates=len(valid)-1)
        matches = [r for r in manifest['sweeps'] if (r['source_sha256'], r['sweep_id']) ==
                   (source['source_sha256'], source['sweep_id'])]
        if matches != [summary]:
            raise ValueError('逐段统计与帧记录不一致')
        groups.append((source, rows, summary))
    if order != keys:
        raise ValueError('全局帧序必须符合输入段序及原始帧序')
    invalid = Counter(r['exclusion_reason'] for r in frames if r['exclusion_reason'] is not None)
    totals = dict(total=len(frames), valid_pose=len(frames)-sum(invalid.values()), holdout=4, candidates=cursor)
    if any(manifest[k] != value for k, value in totals.items()) or dict(invalid) != manifest['excluded_by_reason']:
        raise ValueError('全局计数与帧记录不一致')
    return groups


def audit_selection(selection_path, data, out, *, review=None, calibration_gate=None):
    manifest = read_json(selection_path)
    groups = check_selection(manifest)
    before = {str(selection_path): digest(selection_path)}
    if review is not None:
        before[str(review)] = digest(review)
    if calibration_gate is not None:
        before[str(calibration_gate)] = digest(calibration_gate)
    evidence, poses, indices = [], [], []
    for source, rows, summary in groups:
        path = data/source['file']
        file_hash = digest(path)
        if file_hash != source['source_sha256']:
            raise ValueError(f'原始 HDF5 哈希不符：{path}')
        with h5py.File(path, 'r') as file:
            sweep = read_sweep(file, source['sweep_id'], 0, None, source['max_pose_gap_s'])
            np.testing.assert_array_equal(sweep.ids, [r['frame_id'] for r in rows])
            np.testing.assert_allclose(sweep.times, [r['timestamp_s'] for r in rows], atol=1e-12, rtol=0)
            np.testing.assert_equal(sweep.geometry.shape, source['shape_yx'])
            np.testing.assert_equal(sweep.geometry.first_row, source['first_valid_row'])
            np.testing.assert_allclose(sweep.geometry.image_from_pixel, source['T_I_from_original_pixel'], atol=1e-12, rtol=0)
            valid = sweep.reasons == 'ok'
            np.testing.assert_array_equal(valid, [r['exclusion_reason'] is None for r in rows])
            for i, row in enumerate(rows):
                if not valid[i] and str(sweep.reasons[i]) != row['exclusion_reason']:
                    raise ValueError(f'原始位姿排除原因不符：{frame_key(row)}')
            selected = np.array([r['split'] == 'candidate' for r in rows])
            np.testing.assert_equal(bool(np.isfinite(sweep.end_poses[selected]).all()), True)
            np.testing.assert_equal(bool((selected & ~valid).any()), False)
            evidence.append(dict(file=str(path.resolve()), sha256=file_hash, bytes=path.stat().st_size,
                                 **summary, invalid_frames=[r for r in rows if r['exclusion_reason']],
                                 original_times_exact=True, recomputed_sync_exact=True))
            poses.append(sweep.end_poses)
            indices.extend(rows)
    if review is not None:
        with review.open(encoding='utf-8-sig', newline='') as file:
            reviewed = list(csv.DictReader(file))
        lookup = {frame_key(row): row for row in reviewed}
        if len(lookup) != len(reviewed) or set(lookup) != {frame_key(r) for r in indices}:
            raise ValueError('复核表联合来源键存在重复或缺失')
        for row in indices:
            other = lookup[frame_key(row)]
            if (other['split'] != row['split'] or other['file'] != row['file']
                    or (other['exclusion_reason'] or None) != row['exclusion_reason']):
                raise ValueError('复核表与冻结清单的数据划分不符')
    if calibration_gate is not None:
        gate = read_json(calibration_gate)
        if (gate['status'] != 'awaiting_extrinsic_calibration' or gate['calibration'] is not None
                or gate['selection']['sha256'] != digest(selection_path)):
            raise ValueError('标定门禁与冻结清单状态不符')
    selected = np.array([r['split'] == 'candidate' for r in indices])
    holdout = np.array([r['split'] == 'holdout' for r in indices])
    valid = np.array([r['exclusion_reason'] is None for r in indices])
    np.savez(out/'source_poses_unverified.npz',
             source_sha256=[r['source_sha256'] for r in indices], sweep_id=[r['sweep_id'] for r in indices],
             frame_id=[r['frame_id'] for r in indices], frame_time_s=[r['timestamp_s'] for r in indices],
             selected=selected, holdout=holdout, valid_pose=valid, T_unverified_from_E=np.concatenate(poses))
    candidate_keys = {frame_key(r) for r in indices if r['split'] == 'candidate'}
    excluded_keys = {frame_key(r) for r in indices if r['split'] != 'candidate'}
    report = dict(status='passed', real_reconstruction_status='blocked_missing_verified_extrinsics_and_independent_points',
                  selection=str(selection_path.resolve()), sources=evidence, total=len(indices), valid_pose=int(valid.sum()),
                  holdout=int(holdout.sum()), candidates=int(selected.sum()),
                  leaked_keys=len(candidate_keys & excluded_keys), actual_plus_frames=0,
                  review_keys_checked=len(indices) if review else 0, coordinate_frame='unverified',
                  fixed_extrinsics=None, independent_point_error_mm=None,
                  source_checksums='full-file SHA-256 verified', selection_checksums=before)
    if {path: digest(Path(path)) for path in before} != before:
        raise ValueError('只读对照在核查期间发生变化')
    write_json(out/'candidate_index.json', dict(identity_fields=['source_sha256', 'sweep_id', 'frame_id'],
                                               stage='pre_image_qc_candidates', frames=indices))
    write_json(out/'manifest.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--selection', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--review', type=Path)
    parser.add_argument('--calibration-gate', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    if Path(__file__).resolve().parents[1]/'outputs' not in out.parents:
        parser.error('--out 必须位于本工作树 outputs/ 下')
    out.mkdir(parents=True)
    try:
        report = audit_selection(args.selection, args.data, out, review=args.review, calibration_gate=args.calibration_gate)
    except (OSError, RuntimeError, ValueError, AssertionError) as err:
        write_json(out/'manifest.json', dict(status='failed', error=str(err)))
        raise
    print(f'{out} | {report["total"]} 帧 | 候选 {report["candidates"]} | 泄漏 {report["leaked_keys"]} | 实拍重建等待标定')


if __name__ == '__main__':
    main()
