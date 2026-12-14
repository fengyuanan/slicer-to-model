import numpy as np
import pyvista as pv
import SimpleITK as sitk
from vtkmodules.util.numpy_support import vtk_to_numpy
from vtkmodules.vtkImagingStencil import vtkImageStencilToImage, vtkPolyDataToImageStencil

from core.mesh import field_mesh
from core.metrics import mask_surface_distances, volume_metrics
from core.spatial import bounds, physical_box
from core.surface_distance import surface_distances
from .segmentation import LPS_TO_RAS, ras_affine, read_grid
from .meshing import cropped_sdf

REFERENCE_FORMATS = {"mesh": (".ply", ".stl", ".vtk", ".obj"), "mask": (".nii.gz", ".nii", ".nrrd", ".seg.nrrd")}
GRID_MARGIN_MM = 2.0
MESH_DEFAULTS = {"interp_spacing_mm": 0.5, "smooth_sigma_mm": 0.8, "eval_voxel_mm": 0.5, "surface_tol_mm": 1.0}


def mesh_settings(config, **overrides):
    settings = {}
    for name, default in MESH_DEFAULTS.items():
        value = overrides.get(name)
        value = config.get(name, default) if value is None else value
        if name == "interp_spacing_mm" and value is None:
            value = 0
        try:
            value = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} 必须是数值。") from exc
        can_be_zero = name != "eval_voxel_mm"
        if not np.isfinite(value) or value < 0 or (value == 0 and not can_be_zero):
            raise ValueError(f"{name} 必须是{'非负' if can_be_zero else '正的'}有限数值。")
        settings[name] = value
    return settings


def reference_paths(directory, organs):
    if not directory.is_dir():
        raise ValueError(f"3D Slicer 基准目录不存在或不是目录：{directory}。")
    references = {}
    for organ in organs:
        matches = [(kind, directory / f"{organ}{suffix}")
                   for kind, suffixes in REFERENCE_FORMATS.items() for suffix in suffixes
                   if (directory / f"{organ}{suffix}").is_file()]
        matches.extend(("mesh", directory / f"{organ}{source_suffix}{suffix}")
                       for source_suffix in (".nii.gz", ".nii") for suffix in REFERENCE_FORMATS["mesh"]
                       if (directory / f"{organ}{source_suffix}{suffix}").is_file())
        if len(matches) > 1:
            files = "、".join(path.name for _, path in matches)
            raise ValueError(f"{organ} 有多个 3D Slicer 基准（{files}），请只保留一个。")
        if matches:
            references[organ] = matches[0]
    if not references:
        raise ValueError(f"3D Slicer 基准目录没有匹配的器官文件：{directory}。")
    return references


def read_reference_mask(path, ct):
    reference = (read_grid(path, allow_vector=True) if path.name.lower().endswith((".nii", ".nii.gz"))
                 else sitk.ReadImage(str(path)))
    if reference.GetDimension() != 3:
        raise ValueError(f"基准需要三维掩膜：{path}。请导出单器官二值掩膜。")
    for name in ("Size", "Spacing", "Origin", "Direction"):
        actual = getattr(reference, f"Get{name}")()
        expected = getattr(ct, f"Get{name}")()
        aligned = actual == expected if name == "Size" else np.allclose(actual, expected, atol=1e-4, rtol=0)
        if not aligned:
            raise ValueError(f"基准掩膜的 {name} 与缓存 CT 不一致：{path}。请用缓存 CT 作为 Slicer 的 Reference volume。")
    values = sitk.GetArrayViewFromImage(reference)
    labels = np.unique(values)
    # .seg.nrrd 的不同分层可能复用相同的标签值，需同时检查段 ID。
    segments = sum(key.startswith("Segment") and key.endswith("_ID") for key in reference.GetMetaDataKeys())
    if len(labels) > 2 or np.count_nonzero(labels > 0) > 1 or segments > 1 or not np.isfinite(labels).all():
        raise ValueError(f"基准包含多个标签、多个分段或无效值：{path}。请导出单器官二值掩膜。")
    foreground = values > 0
    if foreground.ndim == 4:
        foreground = foreground.any(axis=-1)
    mask = sitk.GetImageFromArray(foreground.astype(np.uint8))
    mask.CopyInformation(reference)
    return mask


def read_reference_mesh(path, coord_system):
    mesh = pv.read(path)
    if not isinstance(mesh, pv.PolyData):
        raise ValueError(f"基准文件需要包含多边形表面网格：{path}。")
    mesh = mesh.clean(polys_to_lines=False).triangulate()
    if not mesh.n_cells or not np.isfinite(mesh.points).all() or mesh.area <= 0:
        raise ValueError(f"基准文件没有可评估的三角面：{path}。")
    if coord_system == "lps":
        # LPS 到 RAS 保留三角形朝向，只翻转 R、A 两轴坐标。
        mesh.points = mesh.points * LPS_TO_RAS.diagonal()[:3]
    return mesh


def evaluation_grid(box, voxel_mm):
    # 将 RAS 体素边界锚定在步长的整数倍，原点对应首个体素中心。
    lower = np.floor((box[:, 0] - GRID_MARGIN_MM) / voxel_mm)
    upper = np.ceil((box[:, 1] + GRID_MARGIN_MM) / voxel_mm)
    return (lower + 0.5) * voxel_mm, tuple(int(n) for n in upper - lower)


def voxelize(mesh, origin_ras, size_xyz, voxel_mm):
    stencil = vtkPolyDataToImageStencil()
    stencil.SetInputData(mesh)
    stencil.SetOutputOrigin(*origin_ras)
    stencil.SetOutputSpacing(voxel_mm, voxel_mm, voxel_mm)
    stencil.SetOutputWholeExtent(*(i for n in size_xyz for i in (0, n - 1)))
    image = vtkImageStencilToImage()
    image.SetInputConnection(stencil.GetOutputPort())
    image.SetOutputScalarTypeToUnsignedChar()
    image.SetInsideValue(1)
    image.SetOutsideValue(0)
    image.Update()
    return vtk_to_numpy(image.GetOutput().GetPointData().GetScalars()).reshape(size_xyz[::-1]).view(bool)


def resample_mask(image, origin_ras, size_xyz, voxel_mm):
    # SimpleITK 用 LPS 表示同一组 RAS 评估体素中心。
    axes = LPS_TO_RAS[:3, :3].astype(float)
    sampled = sitk.Resample(image, size_xyz, sitk.Transform(3, sitk.sitkIdentity), sitk.sitkNearestNeighbor,
                            tuple(axes @ origin_ras), (voxel_mm,) * 3, tuple(axes.ravel()), 0, sitk.sitkUInt8)
    return sitk.GetArrayFromImage(sampled).view(bool)


def evaluate_overlap(mesh, reference, voxel_mm, surface_tol_mm, *, truncated=False):
    mask_reference = isinstance(reference, sitk.Image)
    if mask_reference:
        foreground = sitk.GetArrayViewFromImage(reference).view(bool)
        if not foreground.any():
            return {"status": "empty_reference", "note": "基准掩膜没有前景体素。"}
        ref_box = physical_box(*bounds(foreground), ras_affine(reference)).T
    else:
        ref_box = np.reshape(reference.bounds, (3, 2))

    box = np.reshape(mesh.bounds, (3, 2))
    disjoint = bool(np.any(np.maximum(box[:, 0], ref_box[:, 0]) > np.minimum(box[:, 1], ref_box[:, 1])))
    scores = {"disjoint_bounds": disjoint}
    # 截断及开放、非流形表面没有可靠的内部，仍可评估可见表面的距离。
    if truncated or mesh.n_open_edges or (not mask_reference and reference.n_open_edges):
        ref_surface = reference
        if mask_reference:
            ref_surface = None
            if not foreground.all():
                field, affine, _ = cropped_sdf(foreground, reference, 1)
                ref_surface = field_mesh(field, field < 0, affine)
        if ref_surface is not None:
            scores.update(surface_distances(mesh, ref_surface, tolerance_mm=surface_tol_mm))
        scores.update(status="open_surface_skipped", note="表面开放或截断，体积重叠率不可用。")
        return scores

    if disjoint and not mask_reference:
        # 共用 RAS 格点，跳过两个包围盒之间无前景的区域。
        n = np.count_nonzero(voxelize(mesh, *evaluation_grid(box, voxel_mm), voxel_mm))
        m = np.count_nonzero(voxelize(reference, *evaluation_grid(ref_box, voxel_mm), voxel_mm))
        intersection = 0
    else:
        union = np.column_stack((np.minimum(box[:, 0], ref_box[:, 0]), np.maximum(box[:, 1], ref_box[:, 1])))
        origin, size = evaluation_grid(union, voxel_mm)
        predicted = voxelize(mesh, origin, size, voxel_mm)
        truth = (resample_mask(reference, origin, size, voxel_mm) if mask_reference
                 else voxelize(reference, origin, size, voxel_mm))
        n, m = np.count_nonzero(predicted), np.count_nonzero(truth)
        intersection = np.count_nonzero(predicted & truth)
        if mask_reference and n and m:
            scores.update(mask_surface_distances(predicted, truth, voxel_mm))
    if not mask_reference:
        scores.update(surface_distances(mesh, reference, tolerance_mm=surface_tol_mm))

    scores.update(volume_metrics(n, m, intersection, voxel_mm ** 3))
    if n and m:
        scores["status"] = "ok"
    else:
        scores.update(status="empty_voxels", note="评估格点上有一侧没有前景，检查体素步长。")
    return scores


def print_overlap(rows, *, voxel_mm, surface_tol_mm):
    if voxel_mm is None:
        print("Overlap Rate = 掩膜交集体素数 / Slicer 前景体素数（原始 CT 网格）")
    else:
        reference = "同源输入掩膜体积" if any(source == "同源输入掩膜" for _, source, _ in rows) else "3D Slicer 参考体积"
        print(f"Overlap Rate = 交集体积 / {reference}（评估步长 {voxel_mm:g} mm）")
    print(f"{'Organ':<29} {'Reference':<16} {'Overlap Rate':>12} {'Precision':>10} {'Dice':>10} "
          f"{'Vol Diff':>10} {'ASSD(mm)':>10} {'HD95(mm)':>10}  Note")
    for organ, source, scores in rows:
        overlap, precision, dice = [f"{scores[name]:.2%}" if scores.get(name) is not None else "N/A"
                                    for name in ("overlap_rate", "precision", "dice")]
        volume_diff = f"{scores['volume_diff_fraction']:+.2%}" if scores.get("volume_diff_fraction") is not None else "N/A"
        assd, hd95 = [f"{scores[name]:.3f}" if scores.get(name) is not None else "-"
                      for name in ("assd_mm", "hd95_mm")]
        note = scores.get("note", "")
        if scores["status"] == "missing_reference":
            note = f"missing_reference: {note}"
        if scores["status"] == "open_surface_skipped" and "surface_overlap_at_tol" in scores:
            note += f" 表面重合率（{surface_tol_mm:g} mm）={scores['surface_overlap_at_tol']:.2%}"
        print(f"{organ:<29} {source:<16} {overlap:>12} {precision:>10} {dice:>10} "
              f"{volume_diff:>10} {assd:>10} {hd95:>10}  {note}")


def compare_mask(organ, mask, image, path):
    reference_image = read_reference_mask(path, image)
    reference = sitk.GetArrayViewFromImage(reference_image).view(bool)
    reference_count = np.count_nonzero(reference)
    if reference_count:
        scores = volume_metrics(np.count_nonzero(mask), reference_count, np.count_nonzero(mask & reference),
                                float(np.prod(image.GetSpacing())))
        scores["status"] = "ok"
    else:
        scores = {"status": "empty_reference", "note": "基准掩膜没有前景体素。"}
    return organ, "外部Slicer掩膜", scores


def compare_model(organ, mesh, mask, image, references, coord_system, eval_voxel_mm, surface_tol_mm, *, truncated):
    if references is None:
        reference = sitk.GetImageFromArray(mask.astype(np.uint8))
        reference.CopyInformation(image)
        source = "同源输入掩膜"
    else:
        if organ not in references:
            return organ, "外部Slicer参考", {"status": "missing_reference", "note": "缺少该器官的 Slicer 参考。"}
        kind, path = references[organ]
        reference = read_reference_mesh(path, coord_system) if kind == "mesh" else read_reference_mask(path, image)
        source = "外部Slicer网格" if kind == "mesh" else "外部Slicer掩膜"
    scores = evaluate_overlap(mesh, reference, eval_voxel_mm, surface_tol_mm, truncated=truncated)
    notes = [scores.get("note", "")]
    if references is None:
        notes.append("重建保真度")
    elif scores.get("disjoint_bounds"):
        notes.append("包围盒不相交，请检查参考坐标系（RAS/LPS）。")
    scores["note"] = " ".join(filter(None, notes))
    return organ, source, scores
