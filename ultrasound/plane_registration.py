"""P082 相对显示坐标修正。固定切面和标尺，仅估计同向图对的局部平移。"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d, map_coordinates, shift
from scipy.signal import correlate


def _patch(image, uv, radius):
    u, v = uv
    height, width = image.shape
    if not (radius <= u <= width-1-radius and radius <= v <= height-1-radius):
        raise ValueError("局部搜索窗口超出图像")
    dy, dx = np.mgrid[-radius:radius+1, -radius:radius+1]
    return map_coordinates(image, [dy+v, dx+u], order=1, output=float)


def _zncc(reference, moving, mask):
    # 对所有候选位移使用相同的一组移动图像像素。
    count = int(mask.sum())
    if count < 32:
        return None
    weights = mask.astype(float)
    centered = (moving - moving[mask].mean()) * weights
    energy = np.sum(centered**2)
    sums = correlate(reference, weights, mode="valid", method="fft")
    variance = correlate(reference**2, weights, mode="valid", method="fft") - sums**2/count
    if energy < 1e-8 or np.min(variance) < 1e-8:
        return None
    return correlate(reference, centered, mode="valid", method="fft") / np.sqrt(variance * energy)


def estimate_translation(fixed, moving, fixed_uv, moving_uv, px_per_mm,
                         fixed_marks=(), moving_marks=()):
    """从 moving 到 fixed 的初始锚点映射上再加 du,dv，单位为像素，右下为正。"""
    if not np.isfinite(px_per_mm) or px_per_mm < 2:
        raise ValueError("标尺不足以支持局部搜索")
    search = round(px_per_mm)
    radius = round(3 * px_per_mm)
    reference = _patch(fixed, fixed_uv, radius+search)
    target = _patch(moving, moving_uv, radius)
    if not np.isfinite(reference).all() or not np.isfinite(target).all():
        raise ValueError("搜索窗口内出现非有限灰度")
    dy, dx = np.mgrid[-radius:radius+1, -radius:radius+1]
    distance2 = dx**2 + dy**2
    valid = distance2 <= radius**2
    # 移动图排除量尺十字及中心标记。固定图额外留足整个搜索窗的对角位移。
    for center, marks, margin in ((moving_uv, moving_marks, 0),
                                  (fixed_uv, fixed_marks, np.ceil(np.sqrt(2)*search))):
        for u, v in marks:
            valid &= (dx+center[0]-u)**2 + (dy+center[1]-v)**2 > (9+margin)**2
    inner = distance2 <= round(2 * px_per_mm)**2
    fit = valid & inner
    check = valid & ~inner
    report = dict(fixed_uv=list(map(float, fixed_uv)), moving_uv=list(map(float, moving_uv)),
                  search_px=search, fit_pixels=int(fit.sum()), check_pixels=int(check.sum()),
                  applied_uv_px=[0, 0], reasons=[])
    scores = _zncc(reference, target, fit)
    if scores is None:
        report["reasons"].append("insufficient_fit_texture_or_support")
        return report
    row, col = np.unravel_index(scores.argmax(), scores.shape)
    du, dv = int(col-search), int(row-search)
    rows, cols = np.indices(scores.shape)
    far = (rows-row)**2 + (cols-col)**2 >= (px_per_mm/2)**2
    peak = float(scores[row, col])
    margin = peak - float(scores[far].max())
    report.update(candidate_uv_px=[du, dv], fit_before=float(scores[search, search]),
                  fit_candidate=peak, peak_margin=margin)
    # 研究用保守拒绝条件，未按医学容差标定。
    reasons = report["reasons"]
    if max(abs(du), abs(dv)) == search:
        reasons.append("search_boundary")
    if peak < 0.5:
        reasons.append("weak_match")
    if margin < 0.03:
        reasons.append("ambiguous_peak")
    held = _zncc(reference, target, check)
    if held is None:
        reasons.append("insufficient_check_texture_or_support")
    else:
        before, candidate = float(held[search, search]), float(held[row, col])
        report.update(check_before=before, check_candidate=candidate)
        if candidate < 0.3 or candidate < before:
            reasons.append("weak_or_worse_annulus")
    if not reasons:
        report["applied_uv_px"] = [du, dv]
    return report


def _loft_geometry(transverse, longitudinal):
    # 与 patient.py 的 loft 同一约定。中心取包围框中点和最大厚度列中线。
    y, x = np.where(transverse)
    col = np.flatnonzero(longitudinal.any(axis=0))
    if not x.size or np.ptp(x) == 0 or np.ptp(y) == 0 or len(col) < 2:
        raise ValueError("缺少有效轮廓")
    first = longitudinal[:, col].argmax(axis=0)
    last = len(longitudinal)-1-longitudinal[::-1, col].argmax(axis=0)
    high = gaussian_filter1d(first.astype(float), 2)
    low = gaussian_filter1d(last.astype(float), 2)
    depth = low-high
    mid = (low+high)/2
    if depth.max() <= 0:
        raise ValueError("轮廓深度无效")
    return dict(ax=np.array([(x.min()+x.max())/2, (y.min()+y.max())/2]),
                long=np.array([(col[0]+col[-1])/2, mid[depth.argmax()]]),
                extent=np.array([np.ptp(x), np.ptp(y), np.ptp(col)]),
                col=col, mid=mid, depth=depth, span=depth.max())


def _marks(lines):
    points = []
    for u, v, s, t in lines:
        points.extend([(u, v), (s, t), ((u+s)/2, (v+t)/2)])
    return points


def register_p082(evidence, metrics):
    """输入冻结的 evidence.npz 和 metrics 字典。返回 N 的显示毫米坐标和逐图对证据。"""
    images = evidence["images"]
    scale = metrics["ruler_px_per_mm"]
    frames = metrics["frame_index"]
    expected = dict(R_long=3, R_focus=3, R_ax=4, R_focus_ax=4, N_long=6, N_ax=7)
    if images.shape != (8, 400, 780) or any(frames[k] != v for k, v in expected.items()):
        raise ValueError("P082 来源或裁切尺寸不匹配")
    right = _loft_geometry(evidence["R_ax"], evidence["R_long"])
    focus = _loft_geometry(evidence["N_ax"], evidence["N_long"])
    pairs = {}
    for view, key in (("long", "R_focus"), ("ax", "R_focus_ax")):
        fixed, moving = "R_"+view, "N_"+view
        points = np.argwhere(evidence[key])
        if not points.size:
            raise ValueError("缺少配对锚点")
        fixed_uv = points.mean(axis=0)[::-1]
        i, j = frames[fixed], frames[moving]
        pair = estimate_translation(images[i-1], images[j-1], fixed_uv, focus[view], scale,
                                    _marks(metrics["calipers"][fixed]), _marks(metrics["calipers"][moving]))
        pair.update(fixed_frame=i, moving_frame=j)
        pairs[view] = pair

    centers = metrics["centers_display_mm"]
    origin = np.asarray(centers["R"], float)
    before = np.asarray(centers["N"], float)
    width, height, length = metrics["axes_mm"]["R"]
    sx, sy, sz = np.array([width, height, length])/right["extent"]
    depth_scale = height/right["span"]
    u, v = pairs["long"]["fixed_uv"]
    x, y = pairs["ax"]["fixed_uv"]
    du, dv = pairs["long"]["applied_uv_px"]
    dx, dy = pairs["ax"]["applied_uv_px"]

    def section(column):
        mid = np.interp(column, right["col"], right["mid"])
        taper = np.interp(column, right["col"], right["depth"])/right["span"]
        return mid, taper

    mid0, taper0 = section(u)
    nominal = origin + [(right["ax"][0]-x)*sx*taper0, (right["long"][1]-v)*depth_scale,
                        (right["long"][0]-u)*sz]
    if not np.allclose(nominal, before, rtol=0, atol=1e-6):
        raise ValueError("轮廓与上轮中心不匹配，请使用同一份冻结输入")
    mid1, taper1 = section(u+du)
    # 每路只修正其可观测分量。横切面拒绝时锁住原 X，避免随纵向截面缩放漂移。
    delta = np.array([-dx*sx*taper1, -dv*depth_scale, -du*sz])
    after = before + delta
    transform = np.eye(4)
    transform[:3, 3] = delta

    def depth_check(center, axial_v, mid, taper):
        # 第 4 张的深度从未参与纵切面 Y 的拟合。
        axial_y = origin[1] + (right["long"][1]-mid)*depth_scale + (right["ax"][1]-axial_v)*sy*taper
        return dict(long_y_mm=float(center[1]), axial_y_mm=float(axial_y),
                    signed_long_minus_axial_mm=float(center[1]-axial_y),
                    absolute_mm=float(abs(center[1]-axial_y)))

    return dict(before_mm=before.tolist(), after_mm=after.tolist(), delta_mm=delta.tolist(),
                T_display_after_from_before_N=transform.tolist(), pairs=pairs,
                depth_before=depth_check(before, y, mid0, taper0),
                depth_after=depth_check(after, y+dy, mid1, taper1),
                ruler_px_per_mm=scale, display_mm_per_px=dict(x=sx*taper1, y=depth_scale, z=sz),
                frame="patient.py display XYZ mm: left, up, assumed longitudinal sign. Frame 8 layout.",
                fit="Moving inner disk 2 mm ZNCC. Disjoint moving annulus to 3 mm gates acceptance.",
                check="Single axial depth vs longitudinal depth under shared loft assumptions.",
                absolute_3d_error_mm=None)


def _segthy_trials(path, metrics):
    import nibabel as nib

    image = nib.load(path)
    spacing = image.header.get_zooms()
    # NIfTI 数据按 XYZ 存储，以 ZYX 字节序核对主线体素哈希，避免展开浮点体。
    digest = hashlib.sha256(image.dataobj.get_unscaled().T).hexdigest()
    if digest != metrics["source_hash"] or not np.allclose(spacing, metrics["spacing"]):
        raise ValueError("SegThy 003 原始体不匹配")
    if not np.allclose(spacing, spacing[0]):
        raise ValueError("此检查要求各向同性网格")
    step = float(spacing[0])
    rows = []
    errors = []
    for axis, plane in enumerate(("YZ", "XZ", "XY")):
        index = [slice(None)] * 3
        index[axis] = image.shape[axis]//2
        fixed = np.asarray(image.dataobj[tuple(index)].T, dtype=float)
        center = np.array(fixed.shape[::-1])//2
        for du, dv, recoverable in ((4, -5, True), (-3.25, 2.4, True),
                                    (8, 0, False), (15, 10, False)):
            moving = shift(fixed, [-dv, -du], order=1)
            match = estimate_translation(fixed, moving, center, center, 1/step)
            error = float(np.linalg.norm(np.subtract(match["applied_uv_px"], [du, dv]))*step)
            if recoverable:
                errors.append(error)
            rows.append(dict(plane=plane, index=index[axis], expected_uv_px=[du, dv],
                             recoverable=recoverable, applied_error_mm=error, match=match))
    return dict(source=metrics["source"], voxel_sha256=digest, spacing_mm=step,
                trials=rows, recovery_n=len(errors), rms_mm=float(np.sqrt(np.mean(np.square(errors)))),
                max_mm=max(errors), rejected_n=sum(bool(r["match"]["reasons"]) for r in rows),
                passed=all((not row["match"]["reasons"] and row["applied_error_mm"] <= step)
                           if row["recoverable"] else bool(row["match"]["reasons"]) for row in rows))


def _verify_baseline(data, evidence, metrics):
    from PIL import Image

    images = evidence["images"]
    for i, frame in enumerate(images, 1):
        path = data/"甲状腺数据集"/"patient_82"/f"img ({i}).jpeg"
        if hashlib.sha256(path.read_bytes()).hexdigest() != metrics["raw_sha256"][str(i)]:
            raise ValueError(f"第 {i} 张原图哈希不匹配")
        with Image.open(path) as image:
            if not np.array_equal(image.crop(tuple(metrics["crop"])).convert("L"), frame):
                raise ValueError(f"第 {i} 张裁切内容不匹配")
    for key in ("N", "L", "R"):
        if hashlib.sha256(evidence[key]).hexdigest() != metrics["estimated_mask_hash"][key]:
            raise ValueError(f"{key} 分割版本不匹配")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    folder = args.baseline/"P082"
    metrics = json.loads((folder/"metrics.json").read_text(encoding="utf-8"))
    with np.load(folder/"evidence.npz") as evidence:
        _verify_baseline(args.data, evidence, metrics)
        registration = register_p082(evidence, metrics)
    segthy = json.loads((args.baseline/"SegThy003"/"metrics.json").read_text(encoding="utf-8"))
    trials = _segthy_trials(args.data/"ultrasound"/"SegThy"/segthy["source"], segthy)
    inputs = [args.baseline/"patient.py", folder/"evidence.npz", folder/"metrics.json",
              args.baseline/"SegThy003"/"metrics.json", Path(__file__)]
    report = dict(sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},
                  raw_sha256=metrics["raw_sha256"], fixed_mask_sha256=metrics["estimated_mask_hash"],
                  P082=registration, SegThy003=trials)
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out/"registration.json").write_text(json.dumps(report, indent=2, ensure_ascii=False,
                                                        allow_nan=False), encoding="utf-8")
    print("P082 delta XYZ mm", registration["delta_mm"])
    print("SegThy recovery RMS mm", trials["rms_mm"], "rejections", trials["rejected_n"])
    if not trials["passed"]:
        raise SystemExit("已知位移回归失败")


if __name__ == "__main__":
    main()
