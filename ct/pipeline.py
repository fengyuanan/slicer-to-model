import SimpleITK as sitk

from .comparison import (compare_mask, compare_model, mesh_settings, print_overlap, read_reference_mesh,
                         reference_paths)
from .meshing import smooth_mesh_pair
from .official_masks import ORGANS, read_official_mask
from .segmentation import load_cache, read_mask, reset_output
from .volume import filter_volume, load_volume, read_dicom, resample_volume, segment


def reconstruct(input_path, output_path, threshold, *, settings=None):
    output = validate_reconstruction(input_path, output_path)
    source, _ = load_volume(input_path)
    image = filter_volume(resample_volume(source, (0.8, 0.8, 0.8), "linear"), gaussian_mm=0.5, median_mm=0)
    mask = segment(image, lower=threshold, upper=150, opening_mm=0, closing_mm=0.8, keep_largest=0)
    if not mask.any():
        raise ValueError("分割结果为空，请检查灰度阈值。")
    return save_stl_models(output, image, [("threshold", mask)], **(settings or mesh_settings({})),
                           protected=(input_path,))


def reconstruct_official(input_path, output_path, mask_dir, reference_mesh_dir=None, organs=ORGANS, *,
                         reference_lps=False, settings=None):
    output = validate_reconstruction(input_path, output_path)
    validate_reconstruction(mask_dir, output)
    if reference_mesh_dir is not None:
        validate_reconstruction(reference_mesh_dir, output)
        if not reference_mesh_dir.is_dir():
            raise ValueError(f"官方基准目录不存在：{reference_mesh_dir}。")
    if input_path.resolve().parent.name != mask_dir.resolve().parent.name:
        raise ValueError("原始 CT 和 MASKS_DICOM 必须位于同名的病例目录下。")
    for organ in organs:
        if not (mask_dir / organ).is_dir():
            raise ValueError(f"缺少官方掩膜目录：{mask_dir / organ}")

    ct_reader = sitk.ImageSeriesReader()
    source, _ = read_dicom(input_path, None, reader=ct_reader)

    references = None
    if reference_mesh_dir is not None:
        if reference_lps:
            references = {organ: ("mesh", path) for organ in organs
                          if (path := reference_mesh_dir / f"{organ}.vtk").is_file()}
        else:
            print("未确认参考网格的 LPS 坐标，评估同源输入掩膜。")

    masks = ((organ, read_official_mask(mask_dir / organ, source, ct_reader)[0]) for organ in organs)
    return save_stl_models(output, source, masks, **(settings or mesh_settings({})),
                           references=references, coord_system="lps",
                           protected=tuple(p for p in (input_path, mask_dir, reference_mesh_dir) if p is not None))


# 确保输出目录与输入位置分离，避免改到输入数据。
def validate_reconstruction(input_path, output_path):
    source = input_path.resolve()
    output = output_path.resolve()
    if output.is_relative_to(source) or source.is_relative_to(output):
        raise ValueError("输出目录必须与输入数据位置分离，不可互相包含。")
    return output


def save_stl_models(case, image, masks, *, smooth_sigma_mm, eval_voxel_mm, surface_tol_mm, interp_spacing_mm=0.5,
                    references=None, coord_system="ras", evaluate=True, stage="stl", keep=(), protected=()):
    # 复用掩膜重建时保留 masks/ 和 manifest；其他旧产物全部清掉。
    output = reset_output(case, stage, keep=keep, protected=protected)
    rows = []
    count = 0
    for count, (organ, mask) in enumerate(masks, 1):
        try:
            _, after, truncated = smooth_mesh_pair(mask, image, smooth_sigma_mm, interp_spacing_mm,
                                                   include_before=False)
            path = output / f"{organ}.stl"
            after.save(path)
            if evaluate:
                # 评估实际落盘的 STL，包含导出精度的影响。
                mesh = read_reference_mesh(path, "ras")
                rows.append(compare_model(organ, mesh, mask, image, references, coord_system,
                                          eval_voxel_mm, surface_tol_mm, truncated=truncated))
        except (ValueError, RuntimeError) as exc:
            raise ValueError(f"{organ}：{exc}") from exc
    if not count:
        raise ValueError("缓存中没有可重建的器官掩膜。")
    if evaluate:
        print_overlap(rows, voxel_mm=eval_voxel_mm, surface_tol_mm=surface_tol_mm)
    return output


def run_reconstruction(case, args, settings):
    directory = args.slicer_reference_dir
    if args.mode == "compare" and directory is None:
        raise ValueError("compare 需要外部 3D Slicer 参考，请提供 --slicer-reference-dir（或配置 slicer_reference_dir）。")
    branch = getattr(args, "branch", None) or "interp"
    common, manifest, image = load_cache(case, branch)
    records = {name: record for name, record in manifest["masks"].items() if record["status"] in ("ok", "truncated")}
    if not records:
        raise ValueError("缓存中没有可重建的器官掩膜。")
    references = reference_paths(directory, records) if directory is not None else None
    coord_system = args.slicer_coord_system or "ras"
    if args.mode == "compare":
        mask_rows, model_rows, missing_rows = [], [], []
        for organ, record in records.items():
            if organ not in references:
                missing_rows.append((organ, "外部Slicer参考",
                                     {"status": "missing_reference", "note": "缺少该器官的 Slicer 参考。"}))
                continue
            if references[organ][0] == "mask":
                mask_rows.append(compare_mask(organ, read_mask(common, record), image, references[organ][1]))
                continue
            path = common / f"{organ}.stl"
            if not path.is_file():
                raise ValueError(f"缺少最终模型 {path}，请先运行 --mode sdf --branch {branch}。")
            mesh = read_reference_mesh(path, "ras")
            model_rows.append(compare_model(organ, mesh, None, image, references, coord_system,
                                            settings["eval_voxel_mm"], settings["surface_tol_mm"],
                                            truncated=record["status"] == "truncated"))
        if mask_rows:
            print_overlap(mask_rows + missing_rows, voxel_mm=None, surface_tol_mm=settings["surface_tol_mm"])
        if model_rows:
            rows = model_rows if mask_rows else model_rows + missing_rows
            print_overlap(rows, voxel_mm=settings["eval_voxel_mm"], surface_tol_mm=settings["surface_tol_mm"])
        return common
    masks = ((organ, read_mask(common, record)) for organ, record in records.items())
    protected = (directory,) if directory is not None else ()
    return save_stl_models(case, image, masks, **settings, references=references, coord_system=coord_system,
                           evaluate=references is not None or args.self_check,
                           stage=branch, keep=("masks", "manifest.json"), protected=protected)
