"""首轮 TUM 四段 0° 输入：按原帧去重，在标定和融合前固定留出集。"""
from collections import Counter
from math import isfinite

import h5py

from core.io import digest, write_json
from .openhrf import read_sweep


ZERO_DEGREE_SWEEPS = (
    ('transverse_scan_1.hdf5', 2),
    ('transverse_scan_2.hdf5', 2),
    ('longitudinal_scan_1.hdf5', 3),
    ('longitudinal_scan_2.hdf5', 3),
)


def select_frames(sources, out):
    """sources 按处理顺序提供 (文件路径, sweep_id, 标称角度)。"""
    if out.exists():
        raise FileExistsError(out)
    groups = {}
    inputs = []
    duplicates = 0
    for path, sweep_id, angle in sources:
        with h5py.File(path, 'r') as file:
            sweep = read_sweep(file, sweep_id, 0, None)
            sha = sweep.metadata['source_sha256'] or digest(path)
            geometry = sweep.geometry
            inputs.append(dict(file=path.name, source_sha256=sha, sweep_id=sweep_id,
                               angle_deg=angle, max_pose_gap_s=sweep.metadata['max_pose_gap_s'],
                               shape_yx=geometry.shape, first_valid_row=geometry.first_row,
                               T_I_from_original_pixel=geometry.image_from_pixel.tolist()))
            # 子集与原文件共用源哈希和原帧号。先合并同一段，再划分留出集。
            group = groups.setdefault((sha, sweep_id), {})
            for first, batch in sweep.batches():
                if batch.shape[1:] != geometry.shape:
                    raise ValueError(f'{path.name}: B-mode 尺寸与像素坐标不一致')
                for i in range(first, first + len(batch)):
                    frame_id = int(sweep.ids[i])
                    if frame_id in group:
                        duplicates += 1
                        continue
                    reason = str(sweep.reasons[i])
                    time_s = float(sweep.times[i])
                    group[frame_id] = dict(source_sha256=sha, sweep_id=sweep_id, frame_id=frame_id,
                                           file=path.name, angle_deg=angle,
                                           timestamp_s=time_s if isfinite(time_s) else None,
                                           exclusion_reason=None if reason == 'ok' else reason,
                                           split='candidate' if reason == 'ok' else 'excluded',
                                           candidate_order=None)

    frames = []
    sweeps = []
    order = 0
    for (sha, sweep_id), group in groups.items():
        rows = [group[k] for k in sorted(group)]
        valid = [row for row in rows if row['split'] == 'candidate']
        if len(valid) < 2:
            raise ValueError(f'{sha} sweep {sweep_id}: 至少需要一帧候选和一帧留出')
        held = valid[(len(valid) - 1) // 2]
        held['split'] = 'holdout'
        for row in valid:
            if row['split'] == 'candidate':
                row['candidate_order'] = order
                order += 1
        frames.extend(rows)
        sweeps.append(dict(source_sha256=sha, sweep_id=sweep_id, total=len(rows),
                           valid_pose=len(valid), holdout_frame_id=held['frame_id'],
                           candidates=len(valid) - 1))

    manifest = dict(
        run_id=out.name, stage='frame_selection', inputs=inputs, sweeps=sweeps,
        coordinates=dict(image='I: original pixel (column, row, 0) to XYZ mm',
                         world='unverified', calibration='not_applied', grid=None),
        holdout_policy='one lower median of unique pose-valid frames per source sweep; within-phantom only',
        candidate_order='zero-based, source sweep input order then original frame ID, before image QC',
        total=len(frames), duplicates_removed=duplicates, valid_pose=order + len(sweeps),
        excluded_by_reason=dict(Counter(r['exclusion_reason'] for r in frames if r['exclusion_reason'])),
        holdout=len(sweeps), candidates=order, fused_frames=0, frames=frames)
    out.mkdir(parents=True)
    write_json(out / 'manifest.json', manifest)
    return manifest
