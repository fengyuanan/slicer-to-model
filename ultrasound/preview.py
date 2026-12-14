import h5py
import numpy as np
from scipy.spatial.transform import Rotation

from core.io import write_json
from .plus import reconstruct_plus
from .probability import fuse_on_grid, matching_probability


def image_plane(geometry):
    # 将列方向、行方向放到局部 X、Y，同时保留原图的像素间距和偏移。
    image_from_pixel = geometry.image_from_pixel
    uv = image_from_pixel[:3, :2]
    u, v = (uv / np.linalg.norm(uv, axis=0)).T
    local_from_image = np.stack((u, v, np.cross(u, v)))
    local_from_pixel = np.eye(4)
    local_from_pixel[:3] = local_from_image @ image_from_pixel[:3]
    return local_from_pixel


def prepare_frame_review(transfer, sweep, predictions, source_id, local_from_pixel):
    geometry = sweep.geometry
    with h5py.File(predictions, 'r') as source:
        probability = matching_probability(source, 'source_sha256', source_id, sweep.sweep_id,
                                           geometry.shape, geometry.first_row)
        lookup = {int(frame): i for i, frame in enumerate(source['frame_id'][:])}
        missing = [int(frame) for frame in sweep.ids if frame not in lookup]
        if missing:
            raise ValueError(f'缺少逐帧概率，首个未匹配的原始帧号为 {missing[0]}')
        threshold = float(source.attrs['threshold'])
        mask = np.zeros((len(sweep.ids), *geometry.shape), np.uint8)
        first = geometry.first_row
        for i, frame in enumerate(sweep.ids):
            mask[i, first:] = probability[lookup[frame], first:] >= threshold
        model_source = str(source.attrs['source'])
    gray = np.concatenate([batch for _, batch in sweep.batches()])
    ras_from_pixel = np.diag([-1., -1., 1., 1.]) @ local_from_pixel
    counts = mask.sum(axis=(1, 2))
    np.savez(transfer, gray=gray, mask=mask, frame_id=sweep.ids, ijk_to_ras=ras_from_pixel,
             initial_item=int(counts.argmax()), first_valid_row=first, threshold=threshold,
             model_source=model_source, sweep_id=sweep.sweep_id)


def reconstruct_preview(out, sweep, local_from_pixel, local_digest, spacing, plus):
    valid = sweep.reasons == 'ok'
    tracked = sweep.end_poses[valid]
    if len(tracked) < 2:
        raise ValueError('局部预览至少需要两帧有效位姿')
    displacement = tracked[:, :3, 3] - tracked[0, :3, 3]
    length = np.linalg.norm(displacement[-1])
    if length == 0:
        raise ValueError('首末有效位姿的平移相同，无法确定扫查方向')
    axis = displacement[-1] / length
    depth = displacement @ axis
    perpendicular = displacement - depth[:, None] * axis
    relative_rotation = tracked[0, :3, :3].T @ tracked[:, :3, :3]
    cropped = local_from_pixel.copy()
    cropped[:3, 3] += cropped[:3, 1] * sweep.geometry.first_row
    matrices = np.full_like(sweep.end_poses, np.nan)
    matrices[valid] = cropped
    matrices[valid, 2, 3] += depth

    out.mkdir(parents=True, exist_ok=False)
    _, _, coverage, meta = reconstruct_plus(plus, out, sweep, valid, matrices, spacing)
    meta['grid']['reference_frame'] = 'local (uncalibrated)'
    position = np.full(len(valid), np.nan)
    position[valid] = depth
    np.savez(out / 'frame_transforms.npz', frame_id=sweep.ids, frame_time_s=sweep.times, valid_pose=valid,
             status=sweep.reasons, T_W_from_E=sweep.end_poses, local_slice_z_mm=position,
             T_local_from_cropped_pixel=matrices)
    manifest = dict(kind=sweep.metadata['kind'], status='uncalibrated_local_preview', coordinate_frame='local',
                    calibration_status='awaiting_extrinsic_calibration',
                    geometry_assumption='Image planes are parallel and perpendicular to the tracked sweep axis.',
                    source_file=sweep.metadata['file'], source_url=sweep.metadata['source_url'],
                    source_revision=sweep.metadata['revision'], source_sha256=sweep.metadata['source_sha256'],
                    local_sha256=local_digest, sweep_id=sweep.sweep_id, image_shape_vu=sweep.geometry.shape,
                    first_valid_row=sweep.geometry.first_row, T_local_from_original_pixel=local_from_pixel.tolist(),
                    image_axes='X: image column, Y: image row (depth), Z: projected sweep displacement',
                    sweep_axis_W=axis.tolist(), sweep_span_mm=float(np.ptp(depth)),
                    max_lateral_deviation_mm=float(np.linalg.norm(perpendicular, axis=1).max()),
                    max_relative_rotation_deg=float(np.rad2deg(Rotation.from_matrix(relative_rotation).magnitude().max())),
                    used_frames=sweep.ids[valid].tolist(), excluded_frames=sweep.ids[~valid].tolist(),
                    grid=meta['grid'], plus=meta, fusion='linear', fill_holes=False,
                    coverage='1 = local interpolation support, 0 = unknown', observed_voxels=int(coverage.sum()),
                    reference_status='no independent reference')
    write_json(out / 'manifest.json', manifest)
    return [dict(source_sha256=sweep.metadata['source_sha256'] or local_digest,
                 sweep_id=sweep.sweep_id, frame_id=int(sweep.ids[i]), image_shape_vu=sweep.geometry.shape,
                 first_valid_row=sweep.geometry.first_row, T_local_from_cropped_pixel=matrices[i])
            for i in np.flatnonzero(valid)]


def preview(sweep, predictions, out, transfer, local_digest, spacing, plus):
    geometry = image_plane(sweep.geometry)
    prepare_frame_review(transfer, sweep, predictions, sweep.metadata['source_sha256'] or local_digest, geometry)
    records = reconstruct_preview(out, sweep, geometry, local_digest, spacing, plus)
    fuse_on_grid(out, [predictions], records, out / 'candidates', coordinate_frame='local')
