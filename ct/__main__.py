import argparse
import re
import sys
from pathlib import Path
from core.io import read_json
from .segmentation import segment_case
from .comparison import MESH_DEFAULTS, mesh_settings
from .official_masks import ORGANS
from .pipeline import reconstruct, reconstruct_official, run_reconstruction


def build_parser(parser=None):
    if parser is None:
        parser = argparse.ArgumentParser(description="CT 掩膜重建与 STL 评估")
    parser.add_argument("--input", type=Path, help="CT NIfTI 或 DICOM 目录")
    parser.add_argument("--output", type=Path, help="输出根目录（默认 outputs）")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--threshold", type=float, help="灰度下限（上限固定为 150）")
    mode.add_argument("--mode", choices=("interp", "totalseg", "segment", "sdf", "compare"),
                      help="标注重建、自动分割、准备掩膜、复用重建、对照评估")
    parser.add_argument("--branch", choices=("interp", "totalseg"), help="已有结果分支（默认 interp）")
    mode.add_argument("--mask-dir", type=Path, help="官方独立组织目录 MASKS_DICOM")
    parser.add_argument("--reference-mesh-dir", type=Path, help="官方 MESHES_VTK 对照目录")
    parser.add_argument("--reference-lps", action="store_true", help="确认官方 VTK 使用 LPS 毫米坐标")
    parser.add_argument("--organs", choices=ORGANS, nargs="+", help="官方组织（默认全部）")
    parser.add_argument("--case-id", help="病例 ID")
    parser.add_argument("--config", type=Path, help="重建与评估参数 JSON")
    parser.add_argument("--synthetic", action="store_true", help="使用内置合成体模")
    parser.add_argument("--series-uid", help="DICOM 序列 UID")
    parser.add_argument("--organ-mask-dir", type=Path, help="同病例标注目录，须含 thyroid_gland.nii.gz")
    parser.add_argument("--lesion-mask", type=Path, help="与 CT 同网格的病灶 NIfTI")
    parser.add_argument("--totalseg-python", default=sys.executable, help="TotalSegmentator 的 Python 路径")
    parser.add_argument("--device", default="gpu", help="分割设备（默认 gpu；支持 gpu:N、cpu）")
    parser.add_argument("--fast", action="store_true", help="使用快速分割模型")
    parser.add_argument("--interp-spacing-mm", type=float, help="SDF 插值步长上限，单位 mm（默认 0.5，0 关闭）")
    parser.add_argument("--smooth-sigma-mm", type=float, help="平滑标准差，mm（默认 0.8）")
    parser.add_argument("--slicer-reference-dir", type=Path, help="外部 Slicer 参考目录（compare 必需）")
    parser.add_argument("--slicer-coord-system", choices=("ras", "lps"), help="参考网格坐标系（默认 ras）")
    parser.add_argument("--self-check", action="store_true", help="无外部参考时评估同源掩膜重建保真度")
    parser.add_argument("--eval-voxel-mm", type=float, help="评估体素边长，mm（默认 0.5）")
    parser.add_argument("--surface-tol-mm", type=float, help="表面距离容差，mm（默认 1.0）")
    return parser


def run(args, parser):
    if args.self_check and args.mode not in ("interp", "totalseg", "sdf"):
        parser.error("--self-check 仅用于 interp、totalseg 或 sdf 重建。")
    prepare = args.mode in ("segment", "interp", "totalseg")
    if args.organ_mask_dir is not None and args.mode not in ("segment", "interp"):
        parser.error("--organ-mask-dir 仅用于 interp 或 segment。")
    if args.mode == "interp" and not (args.organ_mask_dir or args.synthetic):
        parser.error("interp 需要 --organ-mask-dir 或 --synthetic。")
    if args.mode == "totalseg" and args.synthetic:
        parser.error("totalseg 需要真实 CT 输入。")
    if args.branch is not None and args.mode not in ("sdf", "compare"):
        parser.error("--branch 仅用于 sdf 或 compare。")
    if args.fast and (args.mode not in ("segment", "totalseg") or args.organ_mask_dir or args.synthetic):
        parser.error("--fast 仅用于 TotalSegmentator 自动分割。")
    if args.mode == "segment" and (args.slicer_reference_dir or args.slicer_coord_system):
        parser.error("segment 仅准备掩膜，不进行模型评估。")
    if args.mode is None and (args.slicer_reference_dir or args.slicer_coord_system):
        parser.error("--slicer-reference-dir 和 --slicer-coord-system 用于 --mode 重建/评估。")
    if args.mode == "compare" and (args.interp_spacing_mm is not None or args.smooth_sigma_mm is not None):
        parser.error("compare 评估已有结果。调整插值或平滑参数请运行 sdf。")
    parameters = {name: getattr(args, name) for name in MESH_DEFAULTS}
    if args.mode == "segment" and any(value is not None for value in parameters.values()):
        parser.error("平滑与重叠率参数用于 STL 重建。")
    if args.mask_dir is None and (args.reference_mesh_dir is not None or args.organs is not None):
        parser.error("--reference-mesh-dir 和 --organs 只能与 --mask-dir 一起使用。")
    if args.reference_lps and args.reference_mesh_dir is None:
        parser.error("--reference-lps 需要 --reference-mesh-dir。")
    if args.mode is not None:
        if not args.case_id or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", args.case_id):
            parser.error("--mode 需要 --case-id，只使用 ASCII 字母、数字、下划线或连字符。")
        if not prepare and (args.input or args.synthetic or args.lesion_mask or args.series_uid):
            parser.error("sdf 和 compare 使用已有掩膜，不接受 CT 输入。")
        case = (args.output or Path("outputs")) / args.case_id
    elif args.input is None or args.output is None:
        parser.error("--threshold 和 --mask-dir 要求 --input 与 --output。")

    try:
        config = read_json(args.config) if args.config else {}
        if args.mode in ("interp", "totalseg", "sdf", "compare"):
            if args.slicer_reference_dir is None and config.get("slicer_reference_dir"):
                args.slicer_reference_dir = Path(config["slicer_reference_dir"])
            if args.slicer_coord_system is None:
                args.slicer_coord_system = config.get("slicer_coord_system") or "ras"
            if args.slicer_coord_system not in ("ras", "lps"):
                raise ValueError("slicer_coord_system 必须是 ras 或 lps。")
        settings = mesh_settings(config, **parameters)
        if prepare:
            output = segment_case(case, args, config)
            if args.mode == "segment":
                print(f"器官掩膜 {output.resolve()}")
                return
            args.branch = output.name
        if args.mode is not None:
            output = run_reconstruction(case, args, settings)
        elif args.mask_dir is not None:
            output = reconstruct_official(
                args.input, args.output, args.mask_dir, args.reference_mesh_dir, args.organs or ORGANS,
                reference_lps=args.reference_lps, settings=settings,
            )
        else:
            output = reconstruct(args.input, args.output, args.threshold, settings=settings)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"错误：{exc}\n")

    label = "对比病例分支" if args.mode == "compare" else "STL（RAS+ mm）"
    print(f"{label} {output.resolve()}")


def main():
    parser = build_parser()
    run(parser.parse_args(), parser)


if __name__ == "__main__":
    main()
