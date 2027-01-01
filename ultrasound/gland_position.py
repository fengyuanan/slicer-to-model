"""P082 固定 B 版形状，核对纵切面图像平移和 loft 锚点的坐标传递。"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from .plane_registration import _loft_geometry, _marks, _patch


# 绑定已交付的 main 数组，防止同尺寸的另一版体素化进入统计。
SHAPE_SHA256 = "9fc4b3ed5fd26d8da22ffaca0e26e90bf8a5c194238f469accc32b82e0f17cac"
PLANAR_SHA256 = "d921148a9e84e3fbdd4eeb0a2208026a2fbc89ca511708c8d892fbfd7684391a"


def _scores(images, metrics, pair, anchor_change):
    # 固定图 6 的取样点。第三圈在上一轮搜索和验收范围之外。
    scale = metrics["ruler_px_per_mm"]
    inner, check, radius = [round(k*scale) for k in (2, 3, 4)]
    v, u = np.mgrid[-radius:radius+1, -radius:radius+1]
    distance = u*u + v*v
    fixed, moving = np.array(pair["fixed_uv"]), np.array(pair["moving_uv"])
    valid = distance <= radius**2
    margin = np.ceil(np.sqrt(2)*pair["search_px"])
    for center, key, extra in ((moving, "N_long", 0), (fixed, "R_long", margin)):
        for x, y in _marks(metrics["calipers"][key]):
            valid &= (u+center[0]-x)**2 + (v+center[1]-y)**2 > (9+extra)**2
    target = _patch(images[5], moving, radius)
    mapped = fixed + pair["applied_uv_px"]
    # B 把新轮廓的锚点放到了旧锚点的匹配位置，隐含图像位移少了二者之差。
    baseline = _patch(images[2], mapped-anchor_change, radius)
    candidate = _patch(images[2], mapped, radius)
    scores = {}
    for name, mask in (("fit", distance <= inner**2),
                       ("check", (distance > inner**2) & (distance <= check**2)),
                       ("outer", distance > check**2)):
        use = valid & mask
        samples = [a[use] for a in (target, baseline, candidate)]
        if not use.any() or any(np.std(values) == 0 for values in samples):
            raise ValueError("灰度检查缺少有效纹理")
        scores[name] = dict(n=int(use.sum()), B=float(np.corrcoef(*samples[:2])[0, 1]),
                            candidate=float(np.corrcoef(samples[0], samples[2])[0, 1]))
    return scores


def _section(right, u):
    mid = np.interp(u, right["col"], right["mid"])
    taper = np.interp(u, right["col"], right["depth"])/right["span"]
    return mid, taper


def _depth(right, origin, dims, center, axial_v):
    u = right["long"][0] - (center[2]-origin[2])*right["extent"][2]/dims[2]
    mid, taper = _section(right, u)
    y_mid = origin[1] + (right["long"][1]-mid)*dims[1]/right["span"]
    y_ax = y_mid + (right["ax"][1]-axial_v)*dims[1]*taper/right["extent"][1]
    return dict(column_px=float(u), taper=float(taper), axial_y_mm=float(y_ax),
                signed_mm=float(center[1]-y_ax), absolute_mm=float(abs(center[1]-y_ax)))


def _decision(pair, scores, before, candidate, fixed_residual):
    reasons = []
    if pair["reasons"]:
        reasons.append("rejected_source_match")
    if candidate["absolute_mm"] >= before["absolute_mm"] or fixed_residual >= before["absolute_mm"]:
        reasons.append("axial_depth_not_improved")
    if any(row["candidate"] < row["B"] for row in scores.values()):
        reasons.append("image_check_regressed")
    return reasons


def correct_position(evidence, metrics, planar, previous, registration):
    """复用已接受的 6→3 平移。返回从未变换的 changes.shape 到显示系的完整 T。"""
    pair, axial = registration["pairs"]["long"], registration["pairs"]["ax"]
    if hashlib.sha256(np.ascontiguousarray(planar)).hexdigest() != PLANAR_SHA256:
        raise ValueError("图 6、7 轮廓与 main B 版不符")
    if (pair["moving_frame"], pair["fixed_frame"], axial["moving_frame"], axial["fixed_frame"]) != (6, 3, 7, 4):
        raise ValueError("切面对不匹配")
    transform = np.asarray(previous["T"], float)
    expected = np.eye(4)
    expected[:3, 3] = registration["delta_mm"]
    if not (np.allclose(transform, expected) and
            np.allclose(transform, registration["T_display_after_from_before_N"])):
        raise ValueError("上轮变换不匹配")
    right = _loft_geometry(evidence["R_ax"], evidence["R_long"])
    old = _loft_geometry(evidence["N_ax"], evidence["N_long"])
    new = _loft_geometry(planar[1], planar[0])
    scale = metrics["ruler_px_per_mm"]
    dims = np.asarray(metrics["axes_mm"]["R"])
    origin = np.asarray(metrics["centers_display_mm"]["R"])
    nominal = np.asarray(metrics["centers_display_mm"]["N"])
    center = nominal + transform[:3, 3]
    dimensions = np.array([new["extent"][0], new["span"], new["extent"][2]])/scale
    if not (np.allclose(old["long"], pair["moving_uv"]) and
            np.allclose(np.argwhere(evidence["R_focus"]).mean(0)[::-1], pair["fixed_uv"]) and
            np.allclose(np.argwhere(evidence["R_focus_ax"]).mean(0)[::-1], axial["fixed_uv"]) and
            np.allclose(center, registration["after_mm"]) and
            np.allclose(dimensions, previous["dimensions_mm"])):
        raise ValueError("建模锚点或切面尺寸不匹配")

    # 保持同一图像映射 F(p) = p + (固定锚点 + 匹配位移 - 旧移动锚点)。
    # 新建模原点在图 6 内变化后，沿图 3 的纵向和深度比例传递。横切面未通过，锁住 X。
    change = new["long"] - old["long"]
    mm_per_v = dims[1]/right["span"]
    mm_per_u = dims[2]/right["extent"][2]
    delta = np.array([0., -change[1]*mm_per_v, -change[0]*mm_per_u])
    proposed = transform.copy()
    proposed[:3, 3] += delta
    scores = _scores(evidence["images"], metrics, pair, change)
    axial_v = axial["fixed_uv"][1]
    before = _depth(right, origin, dims, center, axial_v)
    if not np.isclose(before["absolute_mm"], registration["depth_after"]["absolute_mm"]):
        raise ValueError("B 版深度投影不一致")
    after = _depth(right, origin, dims, center+delta, axial_v)
    frozen = float(abs(center[1]+delta[1]-before["axial_y_mm"]))
    reasons = _decision(pair, scores, before, after, frozen)
    sensitivity = []
    for offset in (-1, 1):
        sensitivity.append(dict(axial_v_offset_px=offset,
                                B=_depth(right, origin, dims, center, axial_v+offset),
                                candidate=_depth(right, origin, dims, center+delta, axial_v+offset)))
    return dict(T_B=transform.tolist(), T_candidate=proposed.tolist(),
                T=(transform if reasons else proposed).tolist(), reasons=reasons,
                B_center_mm=center.tolist(), candidate_center_mm=(center+delta).tolist(),
                applied_delta_from_B_mm=(np.zeros(3) if reasons else delta).tolist(),
                old_uv=old["long"].tolist(), new_uv=new["long"].tolist(),
                axial_anchor_change_uv=(new["ax"]-old["ax"]).tolist(),
                long_mm_per_uv=[float(mm_per_u), float(mm_per_v)], ruler_mm_per_px=1/scale,
                scores=scores, depth_B=before, depth_candidate=after, fixed_axial_candidate_mm=frozen,
                sensitivity=sensitivity, depth_robust_to_one_px=all(
                    row["candidate"]["absolute_mm"] < row["B"]["absolute_mm"] for row in sensitivity),
                absolute_3d_error_mm=None)


def _plane_evidence(evidence, scale):
    result = {}
    for key, gland in (("R_focus", "R_long"), ("R_focus_ax", "R_ax")):
        focus, lobe = evidence[key], evidence[gland]
        signed = ndi.distance_transform_edt(lobe) - ndi.distance_transform_edt(~lobe)
        result[key] = dict(pixels=int(focus.sum()), outside=int((focus & ~lobe).sum()),
                           min_signed_center_mm=float(signed[focus].min()/scale))
    return result


def _outside_distances(gland, outside_xyz, step):
    # 只取越界点邻域。最近的腺体前景中心必须比裁取边界更近。
    if not len(outside_xyz):
        return dict(n=0, max_mm=None, p95_mm=None)
    zyx = outside_xyz[:, ::-1]
    margin = 24
    low = np.maximum(zyx.min(axis=0)-margin, 0)
    high = zyx.max(axis=0)+margin+1
    region = gland[tuple(map(slice, low, high))]
    if not region.any():
        raise ValueError("越界点邻域内缺少腺体前景")
    values = ndi.distance_transform_edt(~region)[tuple((zyx-low).T)]
    if values.max() >= margin:
        raise ValueError("越界距离超过局部复核范围")
    return dict(n=len(values), max_mm=float(values.max()*step),
                p95_mm=float(np.percentile(values, 95)*step))


def _measure(ijk, translation, gland, metrics, right, signed):
    # 此处才使用体掩膜计数。直接对照按主线最近邻，另在连续坐标反投影到 loft 横切面。
    step = metrics["grid_step"]
    moved = ijk + translation/step
    if np.any(moved < 0) or np.any(moved > np.array(gland.shape[::-1])-1):
        raise ValueError("结节超出显示网格")
    inside = ndi.map_coordinates(gland, moved[:, ::-1].T, order=0, mode="constant")
    relative = moved*step + metrics["grid_origin"] - np.asarray(metrics["centers_display_mm"]["R"])
    width, depth, length = metrics["axes_mm"]["R"]
    u = right["long"][0] - relative[:, 2]*right["extent"][2]/length
    if u.min() < right["col"][0] or u.max() > right["col"][-1]:
        raise ValueError("超出右叶纵切面建模范围")
    mid, taper = _section(right, u)
    y_center = (right["long"][1]-mid)*depth/right["span"]
    x = right["ax"][0] - relative[:, 0]*right["extent"][0]/(width*taper)
    y = right["ax"][1] - (relative[:, 1]-y_center)*right["extent"][1]/(depth*taper)
    # 横切面原图有充足余量。距离按其原始标尺报告，避免解释为三维表面距离。
    distance = ndi.map_coordinates(signed, [y, x], order=1)/metrics["ruler_px_per_mm"]
    outside = np.floor(moved[~inside]+0.5).astype(int)
    return dict(n=len(ijk), outside=int((~inside).sum()), fraction=float((~inside).mean()),
                outside_to_gland_centers=_outside_distances(gland, outside, step),
                shift_mm=translation.tolist(), nearest_shift_voxels=np.floor(translation/step+0.5).astype(int).tolist(),
                continuous_outside=int((distance <= 0).sum()), continuous_fraction=float((distance <= 0).mean()),
                axial_signed_min_mm=float(distance.min()), axial_signed_p05_mm=float(np.percentile(distance, 5)))


def audit_geometry(evidence, metrics, shape, previous, result):
    gland = evidence["R"]
    if (shape.dtype != bool or shape.shape != gland.shape or
            hashlib.sha256(np.ascontiguousarray(shape)).hexdigest() != SHAPE_SHA256):
        raise ValueError("结节必须使用 main 的 changes.npz shape")
    right = _loft_geometry(evidence["R_ax"], evidence["R_long"])
    axial = evidence["R_ax"]
    signed = ndi.distance_transform_edt(axial) - ndi.distance_transform_edt(~axial)
    baseline = np.asarray(result["T_B"])[:3, 3]
    candidate = np.asarray(result["T_candidate"])[:3, 3]
    rows = {}
    for volume, shifts in (
        (evidence["N"], dict(before=np.zeros(3), registration_only=baseline)),
        (shape, dict(shape_only=np.zeros(3), y_only=baseline*[0, 1, 0], z_only=baseline*[0, 0, 1],
                     updated=baseline, candidate=candidate)),
    ):
        ijk = np.argwhere(volume)[:, ::-1]
        for name, shift in shifts.items():
            row = _measure(ijk, shift, gland, metrics, right, signed)
            if name in previous["volumes"]:
                ref = previous["volumes"][name]
                if row["n"] != ref["voxels"] or abs(row["fraction"]-ref["outside_fraction"]) > 1e-10:
                    raise ValueError(f"主线统计复算不符 {name}")
            rows[name] = row
    return rows


def run(original, baseline):
    """original 和 baseline 分别为 guidance 和 seg-reg 两个输出根目录。"""
    original, baseline = Path(original), Path(baseline)
    old = original/"P082"
    current = baseline/"P082"
    registration_file = baseline/"plane-registration"/"registration.json"
    registration = json.loads(registration_file.read_text(encoding="utf-8"))
    metrics = json.loads((old/"metrics.json").read_text(encoding="utf-8"))
    previous = json.loads((current/"metrics.json").read_text(encoding="utf-8"))
    files = [old/"metrics.json", old/"evidence.npz", baseline/"patient.py", current/"metrics.json",
             current/"changes.npz", registration_file, Path(__file__), Path(__file__).with_name("plane_registration.py")]
    hashes = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in files}
    for path in files[:2]:
        if hashes[str(path)] not in registration["sha256"].values():
            raise ValueError("原始证据与上轮配准来源不匹配")
    with np.load(old/"evidence.npz") as evidence, np.load(current/"changes.npz") as changes:
        correction = correct_position(evidence, metrics, changes["planar"], previous, registration["P082"])
        planes = _plane_evidence(evidence, metrics["ruler_px_per_mm"])
        audit = audit_geometry(evidence, metrics, changes["shape"], previous, correction)
    return dict(sha256=hashes, shape_sha256=SHAPE_SHA256, planar_sha256=PLANAR_SHA256,
                grid_origin_xyz_mm=metrics["grid_origin"], step_mm=metrics["grid_step"],
                position=correction, planes=planes, audit=audit,
                units="T maps untransformed main shape in display XYZ mm. Apply once.",
                distances="Axial signed values in source plane mm, positive inside. Grid distances to occupied centers.",
                scope="Relative anchor transfer only. Outer ring and +/-1 pixel sensitivity reported separately.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", required=True, type=Path)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    report = run(args.original, args.baseline)
    serialized = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out/"position.json").write_text(serialized, encoding="utf-8")
    print("B to applied XYZ mm", report["position"]["applied_delta_from_B_mm"])
    for key, row in report["audit"].items():
        print(key, row["outside"], "/", row["n"], row["continuous_outside"])


if __name__ == "__main__":
    main()
