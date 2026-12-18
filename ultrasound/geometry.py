from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def frame_times(intervals):
    # 时间戳取该帧的第一次发射。最后一个发射间隔通往下一帧。
    periods = np.sum(intervals, axis=1, dtype=np.float64)
    return np.r_[0.0, np.cumsum(periods[:-1])]


def synchronize(times, pose_times, translations_m, quaternions, max_gap_s=None):
    gaps = np.diff(pose_times)
    if not len(gaps) or not np.all(gaps > 0):
        raise ValueError("位姿时间戳必须严格递增，至少需要两个样本")
    if max_gap_s is None:
        max_gap_s = 3 * np.median(gaps)
    right = np.searchsorted(pose_times, times).clip(0, len(pose_times) - 1)
    left = np.where(pose_times[right] == times, right, np.maximum(right - 1, 0))
    span = pose_times[right] - pose_times[left]
    quality = np.isfinite(translations_m).all(axis=1) & np.isfinite(quaternions).all(axis=1)
    quality &= np.linalg.norm(quaternions, axis=1) > 0
    reason = np.full(len(times), 'ok', dtype='U20')
    reason[~(quality[left] & quality[right])] = 'missing_pose'
    reason[span > max_gap_s] = 'pose_gap'
    reason[(times < pose_times[0]) | (times > pose_times[-1])] = 'outside_pose_range'
    reason[~np.isfinite(times)] = 'invalid_frame_time'
    valid = reason == 'ok'
    transforms = np.full((len(times), 4, 4), np.nan)
    if valid.any():
        lo, hi = left[valid], right[valid]
        dt = span[valid]
        alpha = np.divide(times[valid] - pose_times[lo], dt, out=np.zeros_like(dt), where=dt > 0)
        position = translations_m[lo] + alpha[:, None] * (translations_m[hi] - translations_m[lo])
        transforms[valid] = np.eye(4)
        if quality.sum() == 1:
            rotations = Rotation.from_quat(quaternions[quality]).as_matrix()
        else:
            rotations = Slerp(pose_times[quality], Rotation.from_quat(quaternions[quality]))(times[valid]).as_matrix()
        transforms[valid, :3, :3] = rotations
        transforms[valid, :3, 3] = position * 1000
    return transforms, reason, float(max_gap_s)


def pose_quaternions(end_poses, valid):
    """导出从 E 转到 W 的 xyzw 单位四元数，保持有效帧的符号连续。"""
    quaternions = np.full((len(end_poses), 4), np.nan)
    if valid.any():
        rotations = Rotation.from_matrix(end_poses[valid, :3, :3]).as_quat()
        # q 与 -q 表示同一旋转。选与上一有效帧同半球的表示。
        for i in range(1, len(rotations)):
            if np.dot(rotations[i - 1], rotations[i]) < 0:
                rotations[i] *= -1
        quaternions[valid] = rotations
    return quaternions


@dataclass
class ImageGeometry:
    shape: tuple  # 原图 (rows, columns)
    image_from_pixel: np.ndarray  # 原图像素 (u,v,0) → 图像物理 XYZ 毫米
    first_row: int = 0

    @classmethod
    def from_coordinates(cls, coordinates_m, start_depth_m):
        xyz = coordinates_m.astype(np.float64) * 1000
        rows, cols = xyz.shape[:2]
        origin = xyz[0, 0]
        du = (xyz[0, -1] - origin) / (cols - 1)
        dv = (xyz[-1, 0] - origin) / (rows - 1)
        predicted = origin + np.arange(cols)[:, None] * du + np.arange(rows)[:, None, None] * dv
        if not np.allclose(predicted, xyz, atol=1e-4, rtol=0):
            raise ValueError("当前 A/PLUS 共用入口需要规则平面像素坐标")
        basis = np.eye(4)
        normal = np.cross(du, dv)
        basis[:3, :3] = np.column_stack((du, dv, normal / np.linalg.norm(normal)))
        basis[:3, 3] = origin
        # 同官方脚本，用成像深度定位首个有效行，保留区域内的灰度零。
        first = int(np.rint((start_depth_m * 1000 - origin[2]) / dv[2]))
        if not 0 <= first < rows:
            raise ValueError(f"成像起始深度对应的行 {first} 超出图像")
        return cls((rows, cols), basis, first)

    @property
    def cropped_affine(self):
        affine = self.image_from_pixel.copy()
        affine[:3, 3] += affine[:3, 1] * self.first_row
        return affine

    @property
    def active_shape(self):
        return self.shape[0] - self.first_row, self.shape[1]

    def corners(self, matrices):
        rows, cols = self.active_shape
        uv = np.array([[0, 0, 0, 1], [cols-1, 0, 0, 1], [cols-1, rows-1, 0, 1], [0, rows-1, 0, 1]])
        return (matrices[:, None, :3, :] @ uv[..., None])[..., 0]


def calibrated_poses(end_poses, calibration):
    if 'bindings' in calibration:
        raise ValueError('多段标定须先用 ultrasound.plus_calibration 核对来源并应用公共坐标变换')
    if not calibration.get('source'):
        raise ValueError("标定 JSON 须注明固定变换的来源 source")
    combined = 'T_E_from_I' in calibration
    if combined and any(key in calibration for key in ('T_E_from_P', 'T_P_from_I')):
        raise ValueError('组合外参与两级外参只能选择一种，避免重复应用变换')
    keys = ('T_E_from_I',) if combined else ('T_E_from_P', 'T_P_from_I')
    if any(key not in calibration for key in keys):
        raise ValueError('标定需要 T_E_from_I 或完整的 T_E_from_P 与 T_P_from_I')
    fixed = np.eye(4)
    for key in keys:
        t = np.asarray(calibration[key], dtype=float)
        if t.shape != (4, 4):
            raise ValueError(f'{key} 需要 4×4 矩阵')
        r = t[:3, :3]
        if (not np.allclose(t[3], [0, 0, 0, 1]) or not np.allclose(r.T @ r, np.eye(3), atol=1e-5)
                or not np.isclose(np.linalg.det(r), 1) or not np.isfinite(t).all()):
            raise ValueError(f'{key} 应为右手系刚体矩阵，平移单位为 mm')
        fixed = fixed @ t
    return end_poses @ fixed
