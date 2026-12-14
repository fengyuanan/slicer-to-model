import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
from contextlib import nullcontext
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import SimpleITK as sitk
from scipy import ndimage

from core.io import digest, read_json, write_image, write_json
from core.spatial import bounds, image_affine, world_points
from .volume import load_volume

ORGANS = ("thyroid_gland", "trachea", "esophagus", "common_carotid_artery_left", "common_carotid_artery_right")
LPS_TO_RAS = np.diag([-1, -1, 1, 1])


def ras_affine(image):
    return LPS_TO_RAS @ image_affine(image)


def read_grid(path, *, allow_vector=False):
    image = sitk.ReadImage(str(path), imageIO="NiftiImageIO")
    if image.GetDimension() != 3 or min(image.GetSize()) < 2:
        raise ValueError(f"需要各轴至少两个体素的三维图像：{path}。")
    if not allow_vector and image.GetNumberOfComponentsPerPixel() != 1:
        raise ValueError(f"需要单通道图像：{path}。")
    units = int(image.GetMetaData("xyzt_units")) & 7 if image.HasMetaDataKey("xyzt_units") else 0
    if units not in (1, 2, 3):
        raise ValueError("NIfTI 空间单位未声明；请先确认坐标并设置长度单位。")
    if image.HasMetaDataKey("sform_code") and int(image.GetMetaData("sform_code")):
        sform = np.array([np.fromstring(image.GetMetaData(f"srow_{axis}"), sep=" ") for axis in "xyz"])
        sform *= {1: 1000, 2: 1, 3: 0.001}[units]
        if not np.allclose(sform, ras_affine(image)[:3], atol=1e-4, rtol=1e-5):
            raise ValueError("NIfTI sform 与可用正交网格不一致（剪切或空间变换冲突）。")
    return image


def validate_output(path, root, protected=()):
    path, root = path.resolve(), root.resolve()
    workspace = Path(__file__).resolve().parents[1]
    data = workspace / "data"
    if (path == root or not path.is_relative_to(root) or workspace.is_relative_to(path)
            or path.is_relative_to(data) or data.is_relative_to(path)):
        raise ValueError(f"拒绝清理非输出子目录或输入数据目录：{path}。")
    for source in protected:
        source = Path(source).resolve()
        if source.is_relative_to(path) or path.is_relative_to(source):
            raise ValueError(f"输出目录与输入数据位置必须分离：{path} / {source}。")
    return path


def reset_output(root, stage, *, keep=(), protected=()):
    path = validate_output(root / stage, root, protected)
    if path != root.resolve() / stage:
        raise ValueError(f"输出目录不能通过链接指向其他目录：{root / stage}。")
    path.mkdir(parents=True, exist_ok=True)
    for child in path.iterdir():
        if child.name in keep:
            continue
        if child.is_symlink() or not child.is_dir():
            child.unlink()
        else:
            shutil.rmtree(child)
    return path


def load_cache(case, branch="interp"):
    if branch not in ("interp", "totalseg"):
        raise ValueError("结果分支必须是 interp 或 totalseg。")
    common = case / branch
    if not (common / "manifest.json").is_file():
        raise ValueError(f"缺少 {branch} 掩膜，请先运行 --mode {branch} 或 --mode segment。")
    manifest = read_json(common / "manifest.json")
    return common, manifest, sitk.ReadImage(str(common / manifest["ct"]))


def read_mask(common, record):
    return sitk.GetArrayFromImage(sitk.ReadImage(str(common / record["file"]))).astype(bool, copy=False)


def mask_stats(mask, affine):
    count = int(np.count_nonzero(mask))
    stats = {"voxels": count, "volume_mm3": count * abs(float(np.linalg.det(affine[:3, :3]))),
             "components": 0, "touches_border": False, "status": "empty", "bbox_zyx": None}
    if count:
        lo, hi = bounds(mask)
        # 包围盒外全为背景，裁剪后统计不改变连通关系。
        crop = tuple(slice(a, b) for a, b in zip(lo, hi))
        stats["components"] = int(ndimage.label(mask[crop])[1])
        stats["bbox_zyx"] = [lo.tolist(), hi.tolist()]
        stats["touches_border"] = bool(np.any(lo == 0) or np.any(hi == mask.shape))
        stats["status"] = "full" if count == mask.size else "truncated" if stats["touches_border"] else "ok"
    return stats


def ellipsoid(shape, affine, center, radii):
    if len(center) != 3 or len(radii) != 3 or min(radii) <= 0:
        raise ValueError("合成病灶需要三维 RAS 中心和三个正的毫米半径。")
    z, y, x = np.ogrid[:shape[0], :shape[1], :shape[2]]
    return sum(((r[0]*x + r[1]*y + r[2]*z + r[3] - c) / rad)**2
               for r, c, rad in zip(affine[:3], center, radii)) <= 1


def phantom():
    shape = (46, 56, 64)
    image = sitk.Image(list(shape[::-1]), sitk.sitkFloat32)
    theta = np.deg2rad(20)
    c, s = np.cos(theta), np.sin(theta)
    image.SetDirection((c, -s, 0, s, c, 0, 0, 0, 1))
    image.SetOrigin((52, -31, 22))
    image.SetSpacing((0.9, 1.1, 1.45))
    affine = ras_affine(image)
    center = world_points((np.array(shape) - 1) / 2, affine)
    objects = (((0, 0, 0), (11, 11, 11), 115), ((17, 0, 0), (3, 4, 13), -850),
               ((15, -9, 0), (3, 3, 11), 55), ((-15, -6, 0), (2.6, 3, 12), 210),
               ((1, 17, 0), (2.8, 3, 12), 210))
    ct = np.full(shape, -100, dtype=np.float32)
    masks = {}
    for organ, (offset, radii, hu) in zip(ORGANS, objects):
        masks[organ] = ellipsoid(shape, affine, center + offset, radii)
        ct[masks[organ]] = hu
    volume = sitk.GetImageFromArray(ct)
    volume.CopyInformation(image)
    lesion = {"center_ras_mm": (center + (1, -2, 0)).tolist(), "radii_ras_mm": [3, 2.5, 4]}
    truth = {"thyroid_center_ras_mm": center.tolist(), "thyroid_radius_mm": 11}
    return volume, masks, lesion, truth


def model_info(python):
    code = '''import importlib.util, importlib.metadata, json
if importlib.util.find_spec("totalsegmentator") is None:
    raise SystemExit("TotalSegmentator is not installed in the selected Python environment.")
from totalsegmentator.map_to_binary import class_map
import torch
print(json.dumps({"version": importlib.metadata.version("TotalSegmentator"), "torch": torch.__version__,
                  "cuda": torch.version.cuda, "cuda_available": torch.cuda.is_available(),
                  "classes": list(class_map["total"].values())}))'''
    result = subprocess.run([python, "-c", code], capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or result.stdout.strip())
    return json.loads(result.stdout.splitlines()[-1])


def predict(python, common, model, raw):
    # 保留用户的权重目录；分离本项目的配置，不发送使用统计。
    env = os.environ.copy()
    home = Path(env.get("TOTALSEG_HOME_DIR", Path.home() / ".totalsegmentator"))
    env.setdefault("TOTALSEG_WEIGHTS_PATH", str(home / "nnunet" / "results"))
    private = common.parent.parent / ".totalsegmentator"
    private.mkdir(exist_ok=True)
    env["TOTALSEG_HOME_DIR"] = str(private.resolve())
    settings = private / "config.json"
    if not settings.exists():
        write_json(settings, {"totalseg_id": "slicer_to_model", "send_usage_stats": False,
                              "prediction_counter": 0, "statistics_disclaimer_shown": True})
    command = [python, "-m", "totalsegmentator.bin.TotalSegmentator", "-i", str(common.parent / "ct.nii.gz"),
               "-o", str(raw), "--task", model["task"], "--device", model["device"], "--roi_subset", *model["roi"]]
    if model["fast"]:
        command.append("--fast")
    start = perf_counter()
    try:
        result = subprocess.run(command, env=env)
    except KeyboardInterrupt:
        raise RuntimeError("TotalSegmentator 已中断。") from None
    if result.returncode:
        raise RuntimeError(f"TotalSegmentator 退出码 {result.returncode}，请查看上方错误。")
    model["runtime_s"] = perf_counter() - start
    missing = [organ for organ in model["roi"] if not (raw / f"{organ}.nii.gz").is_file()]
    if missing:
        raise RuntimeError(f"TotalSegmentator 未生成器官掩膜：{', '.join(missing)}。")
    resolution = "fast" if model["fast"] else "standard"
    model["weight_release"] = f"TotalSegmentator {model['version']} bundled total/{resolution} task mapping"
    model["weights_directory"] = Path(env["TOTALSEG_WEIGHTS_PATH"]).name
    return raw


def segment_case(case, args, config):
    if args.synthetic == (args.input is not None):
        raise ValueError("segment 需要且只接受 --input 或 --synthetic 之一。")
    mask_dir = getattr(args, "organ_mask_dir", None)
    annotations = {}
    if mask_dir is not None:
        if args.synthetic:
            raise ValueError("--organ-mask-dir 需要同病例的真实 CT 输入。")
        annotations = {organ: path for organ in ORGANS if (path := mask_dir / f"{organ}.nii.gz").is_file()}
        if "thyroid_gland" not in annotations:
            raise ValueError(f"器官标注目录缺少 {mask_dir / 'thyroid_gland.nii.gz'}。")
    lesion_spec = config.get("synthetic_lesion")
    if lesion_spec is not None and args.lesion_mask is not None:
        raise ValueError("请在外部病灶掩膜和合成病灶参数中选择一种。")
    model = None
    truth = None
    if args.synthetic:
        image, masks, default_lesion, truth = phantom()
        lesion_spec = lesion_spec or (default_lesion if args.lesion_mask is None else None)
        source, input_sha = "synthetic_phantom", "built-in-phantom-v1"
    else:
        if args.input.is_dir():
            image, info = load_volume(args.input, uid=args.series_uid, ct_only=True)
            if info["intensity_units"] != "HU":
                raise ValueError("DICOM 未确认灰度为 HU，不送入 CT 分割模型。")
            files = sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(args.input), info["series_uid"])
            input_sha = hashlib.sha256("".join(digest(Path(p)) for p in files).encode()).hexdigest()
            source = "dicom_ct_hu"
        else:
            image, input_sha = read_grid(args.input), digest(args.input)
            source = "nifti_ct_hu_declared_by_user"
        if not annotations:
            installed = model_info(args.totalseg_python)
            available = set(installed.pop("classes"))
            missing = [organ for organ in ORGANS if organ not in available]
            if missing:
                raise ValueError(f"TotalSegmentator {installed['version']} 的 total 任务缺少目标类别：{', '.join(missing)}。")
            model = {**installed, "task": "total", "fast": getattr(args, "fast", False), "device": args.device,
                     "roi": list(ORGANS), "missing_classes": missing}
    affine = ras_affine(image)
    shape = image.GetSize()[::-1]
    axes = affine[:3, :3] / image.GetSpacing()
    if not np.allclose(axes.T @ axes, np.eye(3), atol=1e-5):
        raise ValueError("距离场和网格需要正交的毫米网格。")
    request = {"input_sha256": input_sha, "source": source, "model": model.copy() if model else None,
               "lesion_input_sha256": digest(args.lesion_mask) if args.lesion_mask else None, "synthetic_lesion": lesion_spec}
    if annotations:
        request["organ_mask_input_sha256"] = {organ: digest(path) for organ, path in annotations.items()}
    branch = "totalseg" if model is not None else "interp"
    protected = [path for path in (args.input, mask_dir, args.lesion_mask,
                                  getattr(args, "slicer_reference_dir", None)) if path is not None]
    validate_output(case / branch, case, protected)
    for other in ("interp", "totalseg"):
        metadata = case / other / "manifest.json"
        if other != branch and metadata.is_file():
            if read_json(metadata)["request"]["input_sha256"] != input_sha:
                raise ValueError("另一分支来自不同 CT，请使用不同 --case-id，避免混合病例对照。")
    if model is not None and args.device.startswith("gpu") and not model["cuda_available"]:
        raise ValueError("该 Python 环境的 PyTorch 无法使用 CUDA；可显式选择 --device cpu。")

    # 两个分支共享原始 CT；复制 NIfTI 时保留原始采样与头信息。
    ct_path = case / "ct.nii.gz"
    if ct_path.resolve().parent != case.resolve():
        raise ValueError("输出 CT 不能通过链接指向病例目录之外。")
    if ct_path.exists():
        for source_path in protected:
            source_path = Path(source_path).resolve()
            if ct_path.resolve() != source_path and ct_path.resolve().is_relative_to(source_path):
                raise ValueError("输出 CT 不得写入输入目录。")
    common = reset_output(case, branch, protected=protected)
    (common / "masks").mkdir()
    if args.input is not None and args.input.name.lower().endswith(".nii.gz"):
        if args.input.resolve() != ct_path.resolve():
            shutil.copy2(args.input, ct_path)
    else:
        write_image(ct_path, sitk.GetArrayViewFromImage(image), image)
    records = {}

    def save_mask(name, mask, provenance, **details):
        path = common / "masks" / f"{name}.nii.gz"
        write_image(path, mask.astype(np.uint8), image)
        records[name] = {**mask_stats(mask, affine), "file": path.relative_to(common).as_posix(),
                         "sha256": digest(path), "source": provenance, **details}

    temporary = TemporaryDirectory(prefix="prediction-", dir=common) if model is not None else nullcontext(None)
    with temporary as directory:
        raw = predict(args.totalseg_python, common, model, Path(directory)) if model is not None else None
        for organ in ORGANS:
            if args.synthetic:
                save_mask(organ, masks[organ], "synthetic_phantom")
                continue
            if raw is not None:
                original = raw / f"{organ}.nii.gz"
                provenance = "model_prediction"
                details = {}
            else:
                original = annotations.get(organ)
                provenance = "supplied_organ_annotation"
                if original is None:
                    records[organ] = {"status": "missing_annotation", "file": None, "source": provenance}
                    continue
                details = {"annotation_file": original.as_posix()}
            label = read_grid(original)
            aligned = label.GetSize() == image.GetSize() and np.allclose(ras_affine(label), affine, atol=1e-4, rtol=0)
            if not aligned:
                label = sitk.Resample(label, image, sitk.Transform(), sitk.sitkNearestNeighbor)
            mask = sitk.GetArrayViewFromImage(label) > 0
            if annotations and organ == "thyroid_gland" and not mask.any():
                raise ValueError(f"甲状腺标注在 CT 网格上为空：{original}。")
            save_mask(organ, mask, provenance, nearest_resampled=not aligned, **details)

    if args.lesion_mask:
        lesion = read_grid(args.lesion_mask)
        if lesion.GetSize() != image.GetSize() or not np.allclose(ras_affine(lesion), affine, atol=1e-4, rtol=0):
            raise ValueError("病灶掩膜必须与 CT 处于同一网格和 affine；不会自动配准。")
        save_mask("lesion_manual", sitk.GetArrayViewFromImage(lesion) > 0, "user_supplied_annotation_or_segmentation")
    elif lesion_spec is not None:
        mask = ellipsoid(shape, affine, lesion_spec["center_ras_mm"], lesion_spec["radii_ras_mm"])
        save_mask("lesion_synthetic", mask, "synthetic_ellipsoid", parameters=lesion_spec)

    write_json(common / "manifest.json", {"case_id": case.name, "request": request, "model": model,
               "ct": "../ct.nii.gz", "coordinates": "RAS+ mm", "array_order": "ZYX", "shape_zyx": shape,
               "spacing_xyz_mm": image.GetSpacing(), "affine_xyz_to_ras_mm": affine.tolist(),
               "slice_count": image.GetSize()[2], "synthetic_truth": truth, "masks": records})
    return common
