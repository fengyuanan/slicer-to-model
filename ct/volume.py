# 读取切片、统计体数据并按灰度分割。
import re
from pathlib import Path
import numpy as np
import SimpleITK as sitk
from PIL import Image
from scipy import ndimage

# 按输入格式读取体数据，并返回来源与灰度单位信息。
def load_volume(path, *, kind="auto", uid=None, spacing=None, order=None, order_file=None, ct_only=False):
    path = Path(path)
    if kind == "auto":
        if not path.exists():
            raise FileNotFoundError(f"输入不存在：{path}")
        if path.is_dir():
            kind = "dicom"
        elif path.name.lower().endswith((".nii", ".nii.gz")):
            kind = "nifti"
        elif path.suffix.lower() == ".zip":
            raise ValueError("重建不能直接读取 ZIP。请先用 python -m ultrasound ct-import 解码，再将单个 dicom/series_* 目录传给 --input。")
        else:
            raise ValueError(f"不支持的输入格式：{path}。请使用单序列 DICOM 目录或 NIfTI（.nii/.nii.gz）。")

    if kind == "dicom":
        image, info = read_dicom(path, uid, ct_only=ct_only)
    elif kind == "images":
        image, info = read_images(path, spacing, order, order_file)
    else:
        image = sitk.ReadImage(str(path), imageIO="NiftiImageIO")
        units = 0
        if image.HasMetaDataKey("xyzt_units"):
            units = int(image.GetMetaData("xyzt_units")) & 7
        geometry = "NIfTI converted to LPS (mm)"
        if units not in (1, 2, 3):
            geometry = "NIfTI converted to LPS; header spatial unit unknown (nominal mm)"
        info = {
            "kind": "nifti",
            "geometry": geometry,
            "intensity_units": "nifti_values_not_verified_as_HU",
            "nifti_spatial_unit_code": units,
        }
    if image.GetDimension() != 3 or image.GetNumberOfComponentsPerPixel() != 1 or min(image.GetSize()) < 2:
        raise ValueError("建模需要各轴至少两个体素的单通道三维图像。")
    return image, info


# 选出一个 DICOM 序列，按切片的空间顺序拼接成三维体数据。
def read_dicom(directory, uid, *, reader=None, pixel_type=sitk.sitkFloat32, ct_only=False):
    if reader is None:
        reader = sitk.ImageSeriesReader()
    directory = str(directory)
    series_ids = reader.GetGDCMSeriesIDs(directory)
    if uid is None and series_ids:
        if len(series_ids) > 1:
            raise ValueError("目录中有多个序列，请指定序列 UID。")
        uid = series_ids[0]
    if uid not in series_ids:
        raise ValueError("目录中未找到指定的 DICOM 序列。")

    # GDCM 返回按扫描方向排序的文件，并在读取时应用灰度变换。
    files = reader.GetGDCMSeriesFileNames(directory, uid)
    reader.SetFileNames(files)
    reader.SetOutputPixelType(pixel_type)
    reader.MetaDataDictionaryArrayUpdateOn()
    image = reader.Execute()

    # 用首层和轴方向计算规则网格的位置，防止层间几何错误拉歪模型。
    positions = np.array([
        [float(value) for value in reader.GetMetaData(i, "0020|0032").split("\\")]
        for i in range(len(files))
    ])
    direction = np.array(image.GetDirection()).reshape(3, 3)
    if ct_only:
        def tag(i, key):
            return reader.GetMetaData(i, key).strip() if reader.HasMetaDataKey(i, key) else ""

        hu_slices = []
        for i in range(len(files)):
            image_type = tag(i, "0008|0008").upper().split("\\")
            if tag(i, "0008|0060") != "CT" or {"LOCALIZER", "SCOUT"} & set(image_type):
                raise ValueError("只接受 CT 断层序列，不接受定位片或其他模态。")
            axes = np.fromstring(tag(i, "0020|0037").replace("\\", " "), sep=" ")
            spacing_yx = np.fromstring(tag(i, "0028|0030").replace("\\", " "), sep=" ")
            if (axes.size != 6 or spacing_yx.size != 2
                    or not np.allclose(axes, direction[:, :2].T.ravel(), atol=1e-4)
                    or not np.allclose(spacing_yx[::-1], image.GetSpacing()[:2], atol=1e-4)):
                raise ValueError("DICOM 切片方向或平面间距不一致。")
            units = tag(i, "0028|1054").upper()
            # DICOM PS3.3 C.8.2.1：原始常规 CT 的 rescale 输出默认以 HU 表示。
            conventional_ct = (tag(i, "0008|0016") == "1.2.840.10008.5.1.4.1.1.2"
                               and image_type[0] == "ORIGINAL" and len(image_type) >= 3
                               and tag(i, "0018|9361").upper() in ("", "NO")
                               and bool(tag(i, "0028|1052")) and bool(tag(i, "0028|1053")))
            hu_slices.append(units == "HU" or (units == "" and conventional_ct))
    local = (positions - positions[0]) @ direction
    if np.any(np.linalg.norm(local[:, :2], axis=1) > 0.01):
        raise ValueError("DICOM 切片存在平面内位移。")
    heights = local[:, 2]
    expected_heights = np.linspace(0, heights[-1], len(files))
    if np.any(np.diff(heights) <= 1e-4) or not np.allclose(heights, expected_heights, atol=0.01, rtol=0):
        raise ValueError("DICOM 层间距不规则或切片位置重复。")

    is_hu = all(hu_slices) if ct_only else all(
        reader.HasMetaDataKey(i, "0028|1054") and reader.GetMetaData(i, "0028|1054").strip().upper() == "HU"
        for i in range(len(files))
    )
    return image, {
        "kind": "dicom",
        "geometry": "DICOM patient LPS (mm)",
        "intensity_units": "HU" if is_hu else "not_verified_as_HU",
        "series_uid": uid,
        "slice_count": len(files),
        "frame_of_reference_present": reader.HasMetaDataKey(0, "0020|0052"),
    }


# 按指定顺序读取 PNG/JPG 灰度切片，并沿 Z 轴堆叠。
def read_images(directory, spacing, order, order_file):
    if spacing is None or (order is None) == (order_file is None):
        raise ValueError("图片切片需要指定 XYZ 间距，并选择文件名排序或顺序清单。")
    extensions = {".png", ".jpg", ".jpeg"}
    files = sorted(
        path.name for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in extensions
    )
    if order_file is not None:
        lines = Path(order_file).read_text(encoding="utf-8-sig").splitlines()
        names = [line.strip() for line in lines if line.strip()]
        if sorted(names) != files:
            raise ValueError("顺序清单需列出目录中的所有 PNG/JPG 切片，每张一次。")
    else:
        names = files
        if order == "natural":
            # 文件名中的数字按数值排序，例如 slice2 在 slice10 前。
            names.sort(key=lambda name: [
                int(part) if i % 2 else part.casefold()
                for i, part in enumerate(re.split(r"([0-9]+)", Path(name).stem))
            ])

    slices = []
    for name in names:
        with Image.open(directory / name) as opened:
            pixels = np.asarray(opened)
            if pixels.ndim == 3 and pixels.shape[-1] == 3 and np.all(pixels == pixels[..., :1]):
                pixels = pixels[..., 0]
            if pixels.ndim != 2 or opened.mode == "P":
                raise ValueError(f"切片需要使用灰度图：{name}")
            slices.append(pixels.astype(np.float32))

    image = sitk.GetImageFromArray(np.stack(slices))
    image.SetSpacing(tuple(spacing))
    return image, {
        "kind": "images",
        "geometry": "local XYZ; user supplied spacing (nominal mm)",
        "intensity_units": "image_gray_level_not_HU",
        "slice_order": order or "manifest",
        "ordered_slice_names": names,
    }


INTERPOLATORS = {"linear": sitk.sitkLinear, "nearest": sitk.sitkNearestNeighbor, "bspline": sitk.sitkBSpline}


# 用指定插值方法调整体素间距，保持方向和物理视野中心。
def resample_volume(image, spacing, interpolation):
    target = np.asarray(spacing, dtype=float)
    old_size, old_spacing = np.asarray(image.GetSize()), np.asarray(image.GetSpacing())
    size = np.maximum(2, np.ceil(old_size * old_spacing / target - 1e-10)).astype(int)
    direction = np.asarray(image.GetDirection()).reshape(3, 3)
    # 保持方向和视野中心，输出覆盖原体素的物理范围。
    origin = np.asarray(image.GetOrigin()) + direction @ ((old_size - 1) * old_spacing - (size - 1) * target) / 2
    filt = sitk.ResampleImageFilter()
    filt.SetSize(size.tolist())
    filt.SetOutputSpacing(target.tolist())
    filt.SetOutputOrigin(origin.tolist())
    filt.SetOutputDirection(image.GetDirection())
    filt.SetInterpolator(INTERPOLATORS[interpolation])
    filt.UseNearestNeighborExtrapolatorOn()
    filt.SetOutputPixelType(sitk.sitkFloat32)
    return filt.Execute(image)


# 按体素间距和毫米半径生成 ZYX 顺序的球形邻域。
def ball_footprint(radius_mm, spacing_xyz):
    spacing = np.asarray(spacing_xyz)[::-1]
    half = np.floor(radius_mm / spacing + 1e-10).astype(int)
    z, y, x = np.ogrid[-half[0]:half[0]+1, -half[1]:half[1]+1, -half[2]:half[2]+1]
    return ((z * spacing[0])**2 + (y * spacing[1])**2 + (x * spacing[2])**2) <= radius_mm**2 + 1e-10


# 按毫米尺度对体数据执行高斯或中值滤波，并保留原空间信息。
def filter_volume(image, gaussian_mm, median_mm):
    if not (gaussian_mm or median_mm):
        return image
    a = sitk.GetArrayViewFromImage(image).astype(np.float32, copy=False)
    if gaussian_mm:
        a = ndimage.gaussian_filter(a, sigma=gaussian_mm / np.asarray(image.GetSpacing())[::-1], mode="nearest")
    else:
        a = ndimage.median_filter(a, footprint=ball_footprint(median_mm, image.GetSpacing()), mode="nearest")
    out = sitk.GetImageFromArray(a)
    out.CopyInformation(image)
    return out


# 按灰度范围生成掩膜，可执行开闭运算并保留最大的若干连通域。
def segment(image, lower, upper, opening_mm, closing_mm, keep_largest):
    gray = sitk.GetArrayViewFromImage(image)
    mask = gray >= lower
    spacing = image.GetSpacing()
    if upper is not None:
        mask &= gray <= upper
    if opening_mm:
        mask = ndimage.binary_opening(mask, structure=ball_footprint(opening_mm, spacing))
    if closing_mm:
        mask = ndimage.binary_closing(mask, structure=ball_footprint(closing_mm, spacing))
    if keep_largest:
        labels, n = ndimage.label(mask)  # 默认 6 邻域
        counts = np.bincount(labels.ravel())
        selected = np.argsort(-counts[1:], kind="stable")[:keep_largest] + 1
        lookup = np.zeros(n + 1, dtype=bool)
        lookup[selected] = True
        mask = lookup[labels]
    return mask
