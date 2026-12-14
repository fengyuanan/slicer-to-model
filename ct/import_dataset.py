import argparse
import csv
from pathlib import Path, PurePosixPath
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile

import SimpleITK as sitk

from .volume import load_volume


def import_dataset(archive_path, output):
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"输出路径已存在：{output}")
    output.parent.mkdir(parents=True, exist_ok=True)

    # 在同一磁盘准备完整结果，成功后再发布到目标位置。
    with ZipFile(archive_path) as archive, TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / "dataset"
        stage.mkdir()
        series = {}
        png_count = 0
        reader = sitk.ImageFileReader()
        reader.SetImageIO("GDCMImageIO")
        for member in sorted(archive.infolist(), key=lambda entry: entry.filename):
            relative = PurePosixPath(member.filename)
            suffix = relative.suffix.lower()
            if member.is_dir() or suffix not in (".dcm", ".png"):
                continue
            if (relative.is_absolute() or any(c in member.filename for c in "\\:")
                    or any(part != part.rstrip(" .") or Path(part).is_reserved() for part in relative.parts)):
                raise ValueError(f"ZIP 条目路径无效：{member.filename}")

            target = stage / "slice.dcm" if suffix == ".dcm" else stage / "png" / Path(*relative.parts)
            if suffix == ".png":
                target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(member) as source, target.open("xb") as stream:
                copyfileobj(source, stream)
            if suffix == ".png":
                png_count += 1
                continue

            reader.SetFileName(str(target))
            reader.ReadImageInformation()
            if not reader.HasMetaDataKey("0020|000e") or not (uid := reader.GetMetaData("0020|000e").strip()):
                raise ValueError(f"DICOM 缺少序列 UID：{member.filename}")
            if uid not in series:
                dicom_dir = Path("dicom") / f"series_{len(series) + 1:03d}"
                (stage / dicom_dir).mkdir(parents=True)
                series[uid] = {"dicom_dir": dicom_dir, "slice_count": 0, "folders": set()}
            entry = series[uid]
            entry["slice_count"] += 1
            entry["folders"].add(str(relative.parent))
            target.rename(stage / entry["dicom_dir"] / f"{entry['slice_count']:04d}_{relative.name}")

        if not series:
            raise ValueError("ZIP 内没有可导入的 .dcm 文件。")

        exported = 0
        with (stage / "series.csv").open("w", newline="", encoding="utf-8-sig") as stream:
            index = csv.writer(stream)
            index.writerow(("series", "series_uid", "source_folders", "slice_count", "dicom_dir", "nrrd", "status", "detail"))
            for uid, entry in series.items():
                dicom_dir = entry["dicom_dir"]
                count = entry["slice_count"]
                nrrd = ""
                if count < 2:
                    status, detail = "single_slice", "只有一张 DICOM 切片。"
                else:
                    try:
                        image, _ = load_volume(stage / dicom_dir)
                    except (ValueError, RuntimeError) as exc:
                        status, detail = "volume_rejected", str(exc)
                    else:
                        volume_path = Path("volumes") / f"{dicom_dir.name}.nrrd"
                        (stage / volume_path.parent).mkdir(exist_ok=True)
                        sitk.WriteImage(image, str(stage / volume_path), useCompression=True)
                        nrrd = volume_path.as_posix()
                        status, detail = "exported", ""
                        exported += 1
                index.writerow((dicom_dir.name, uid, " | ".join(sorted(entry["folders"])), count,
                                dicom_dir.as_posix(), nrrd, status, detail))
        stage.rename(output)
    return len(series), exported, png_count


def build_parser(parser=None):
    if parser is None:
        parser = argparse.ArgumentParser(description="从 ZIP 导入 DICOM、PNG 并导出 NRRD")
    parser.add_argument("--input", type=Path, required=True, help="含 .dcm 切片的 ZIP 压缩包")
    parser.add_argument("--output", type=Path, required=True, help="新建的导入目录")
    return parser


def run(args, parser):
    try:
        total, exported, png_count = import_dataset(args.input, args.output)
    except (BadZipFile, OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"导入失败：{exc}\n")
    print(f"已导入 {total} 个 DICOM 序列和 {png_count} 张 PNG，其中 {exported} 个序列已导出 NRRD。")
    print(f"序列索引：{args.output.resolve() / 'series.csv'}")


def main():
    parser = build_parser()
    run(parser.parse_args(), parser)


if __name__ == "__main__":
    main()
