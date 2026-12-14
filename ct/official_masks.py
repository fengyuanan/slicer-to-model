import numpy as np
import SimpleITK as sitk

from .volume import read_dicom

ORGANS = ("liver", "livertumor", "artery", "portalvein", "venoussystem")


# 与原始 CT 按空间顺序逐层比较；此处不做重采样或配准。
def read_official_mask(directory, reference, ct_reader):
    reader = sitk.ImageSeriesReader()
    image, info = read_dicom(directory, None, reader=reader, pixel_type=sitk.sitkUnknown)
    if image.GetNumberOfComponentsPerPixel() != 1:
        raise ValueError("官方掩膜必须为单通道图像。")
    if not image.IsSameImageGeometryAs(reference, 1e-4, 1e-5):
        raise ValueError("官方掩膜与原始 CT 的三维网格不一致。")

    geometry_tags = {"0020|0032": 1e-4, "0020|0037": 1e-5, "0028|0030": 1e-5,
                     "0028|0010": 0, "0028|0011": 0}
    frame_tag = "0020|0052"
    frame_matches = set()
    for i in range(info["slice_count"]):
        for tag, tolerance in geometry_tags.items():
            if not (reader.HasMetaDataKey(i, tag) and ct_reader.HasMetaDataKey(i, tag)):
                raise ValueError(f"第 {i + 1} 层缺少几何标签 {tag}。")
            actual = [float(v) for v in reader.GetMetaData(i, tag).split("\\")]
            expected = [float(v) for v in ct_reader.GetMetaData(i, tag).split("\\")]
            if not np.allclose(actual, expected, atol=tolerance, rtol=0):
                raise ValueError(f"第 {i + 1} 层的几何标签 {tag} 与原始 CT 不一致。")
        if reader.HasMetaDataKey(i, frame_tag) and ct_reader.HasMetaDataKey(i, frame_tag):
            frame_matches.add("match" if reader.GetMetaData(i, frame_tag).strip()
                              == ct_reader.GetMetaData(i, frame_tag).strip() else "different")
        else:
            frame_matches.add("missing")
        # 标签序列应直接存储二值编码，不能用灰度变换制造出 0/1 或 0/255。
        for tag, identity in (("0028|1052", 0), ("0028|1053", 1)):
            if reader.HasMetaDataKey(i, tag) and float(reader.GetMetaData(i, tag)) != identity:
                raise ValueError(f"第 {i + 1} 层使用了非恒等的 DICOM 标签值变换。")

    data = sitk.GetArrayViewFromImage(image)
    peak = int(data.max())
    if peak not in (1, 255) or not ((data == 0) | (data == peak)).all():
        raise ValueError("官方掩膜必须非空且为 0/1 或 0/255 编码。")
    return data != 0, {
        "series_uid": info["series_uid"],
        "slice_count": info["slice_count"],
        "foreground_label": peak,
        "frame_of_reference_uid_relation": sorted(frame_matches),
        "alignment": "same_case_paths_and_matching_per_slice_geometry",
        "resampled": False,
    }
