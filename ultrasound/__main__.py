import argparse
from datetime import datetime
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import h5py

from core.io import digest, read_json, write_json
from ct import __main__ as ct_cli, import_dataset as ct_import
from .openhrf import read_sweep
from .phantom import synthetic_sweep
from .pipeline import fuse_run, run
from .segmentation import LABELS, export_masks


DEFAULT_PLUS = Path('data/ultrasound/plus-2.9.0/bin/VolumeReconstructor.exe')


def output_path(tag):
    return Path('outputs/ultrasound') / (tag + '_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))


def run_slicer(executable, action, *params):
    # Slicer 使用自己的 Python 环境，通过路径接收数据和参数。
    script = Path(__file__).with_name('slicer_scene.py').resolve()
    arguments = [str(param) for param in params]
    code = f"import runpy; runpy.run_path({str(script)!r})['run']({action!r}, *{arguments!r})"
    subprocess.run([str(executable), '--no-splash', '--ignore-slicerrc', '--python-code', code], check=True)


def ct_mask_arg(value):
    label, _, filename = value.partition('=')
    if label not in LABELS or not filename:
        raise argparse.ArgumentTypeError('需要 组织名=掩膜路径，组织名可用：' + ', '.join(LABELS))
    return label, Path(filename)


def main():
    parser = argparse.ArgumentParser(prog='python -m ultrasound',
                                     description='带位姿的超声三维重建与 CT 几何验证，长度单位为 mm')
    commands = parser.add_subparsers(dest='action', required=True)
    ct_parser = ct_cli.build_parser(commands.add_parser('ct', help='CT 掩膜重建与 STL 评估'))
    import_parser = ct_import.build_parser(commands.add_parser('ct-import', help='从 ZIP 导入 DICOM、PNG 并导出 NRRD'))
    selection = commands.add_parser('select-frames', help='固定 TUM 四段 0° 候选帧和每段一帧的留出集')
    selection.add_argument('directory', type=Path, nargs='?', default=Path('data/ultrasound/thyroid_phantom'))
    selection.add_argument('--out', type=Path, help='新建的清单目录')
    review = commands.add_parser('review-frames', help='按冻结清单生成原图、结节候选和离线人工标注页')
    review.add_argument('selection', type=Path, help='select-frames 生成的 manifest.json')
    review.add_argument('predictions', type=Path, help='各文件名（不含后缀）子目录下的 predictions.h5')
    review.add_argument('--directory', type=Path, default=Path('data/ultrasound/thyroid_phantom'))
    review.add_argument('--out', type=Path)
    stills = commands.add_parser('review-stills', help='按已核对的取景框和图像类型复核独立 JFIF 截图')
    stills.add_argument('selection', type=Path, help='匿名清单：分组、截图哈希、像素裁剪框和叠加类型')
    stills.add_argument('--directory', type=Path, default=Path('data/ultrasound'))
    stills.add_argument('--weights', type=Path, default=Path('data/ultrasound/models/best_resnet34_seed42.pt'))
    stills.add_argument('--out', type=Path)
    for name, help_text in [('inspect', '读取并同步真实 B-mode'), ('reconstruct', '重建外参已知的真实扫查'),
                            ('demo', '运行合成仿体或 CT 斜切片基准')]:
        sub = commands.add_parser(name, help=help_text)
        sub.add_argument('--out', type=Path, help='新运行目录，默认自动命名')
        if name != 'demo':
            sub.add_argument('input', type=Path, help='官方 HDF5 或 ultrasound.fetch 导出的小样本')
            sub.add_argument('--sweep', type=int, default=0)
            sub.add_argument('--start', type=int, default=0, help='相对该文件内 sweep 的起始帧')
            sub.add_argument('--count', type=int, help='默认使用 sweep 剩余所有帧')
            sub.add_argument('--max-pose-gap-s', type=float, help='允许插值的最大位姿间隔，默认中位间隔的三倍')
            sub.add_argument('--calibration', type=Path, help='含 source 及两级外参或 T_E_from_I 的 JSON')
        else:
            sub.add_argument('--count', type=int, default=51)
            sub.add_argument('--sampling', choices=['uniform', 'nonuniform', 'rotating', 'repeated', 'noisy'], default='uniform')
            sub.add_argument('--fuse-labels', action='store_true', help='同时运行解析体模的逐帧腺体与结节融合')
        if name != 'inspect':
            sub.add_argument('--spacing', type=float, default=1.)
            sub.add_argument('--plus', type=Path, default=DEFAULT_PLUS, help='PLUS VolumeReconstructor 可执行文件')
            sub.add_argument('--holdout', type=int, default=0, help='从中间留出 N 个有效帧，用于重投影')
    commands.choices['reconstruct'].add_argument('--selection', type=Path, help='使用 select-frames 冻结的原帧清单')
    commands.choices['reconstruct'].add_argument('--calibration-check', type=Path,
        help='冻结实拍重建需要的 plus_calibration 验收报告 calibration_check.json')
    demo = commands.choices['demo']
    demo.add_argument('--seed', type=int, default=42)
    demo.add_argument('--ct', type=Path, help='从 CT 体数据采样斜切片，以同一 CT 为参考')
    demo.add_argument('--ct-mask', type=ct_mask_arg, metavar='NAME=FILE',
                      help='按同网格二值标注定位并融合组织，例如 thyroid=thyroid_gland.nii.gz')
    evaluation = commands.add_parser('evaluate', help='用独立逐帧二值标注评价二维预测')
    evaluation.add_argument('predictions', type=Path)
    evaluation.add_argument('--reference', type=Path, required=True, help='包含来源与逐帧 mask 路径的 JSON')
    evaluation.add_argument('--out', type=Path)
    annotations = commands.add_parser('import-annotations', help='把原图 PNG 或复核页轮廓转换为逐类融合 HDF5')
    annotations.add_argument('template', type=Path, help='同批预测 HDF5，用于核对原图尺寸和来源')
    annotations.add_argument('--reference', type=Path, required=True)
    annotations.add_argument('--out', type=Path, required=True, help='新建的输出 HDF5 路径')
    check = commands.add_parser('check-calibration', help='用独立空间参考点评价坐标链')
    check.add_argument('input', type=Path)
    check.add_argument('--calibration', type=Path, required=True)
    check.add_argument('--points', type=Path, required=True)
    check.add_argument('--sweep', type=int, default=0)
    check.add_argument('--out', type=Path)
    handoff = commands.add_parser('export', help='导出含相对路径的三维体、组织和坐标数据包')
    handoff.add_argument('run', type=Path)
    handoff.add_argument('--structures', type=Path, required=True, action='append', help='可重复指定逐类结构目录')
    handoff.add_argument('--out', type=Path)
    handoff.add_argument('--slicer', type=Path, help='同时生成包内的多结构场景')
    predict = commands.add_parser('predict', help='对 TUM 原始 B-mode 预测逐帧结节概率')
    predict.add_argument('input', type=Path)
    predict.add_argument('--sweep', type=int, default=0)
    predict.add_argument('--start', type=int, default=0)
    predict.add_argument('--count', type=int)
    predict.add_argument('--weights', type=Path, default=Path('data/ultrasound/models/best_resnet34_seed42.pt'))
    predict.add_argument('--device', choices=['cpu', 'cuda'], help='默认优先使用 GPU')
    predict.add_argument('--out', type=Path)
    fuse = commands.add_parser('fuse', help='在已标定重建的网格上融合逐帧概率并导出组织模型')
    fuse.add_argument('run', type=Path)
    fuse.add_argument('predictions', nargs='+', type=Path, help='逐类逐来源的 HDF5 概率或标签文件')
    fuse.add_argument('--out', type=Path)
    preview = commands.add_parser('preview', help='生成 TUM 平行切片局部三维预览和逐帧查看场景')
    preview.add_argument('input', type=Path)
    preview.add_argument('predictions', type=Path)
    preview.add_argument('--sweep', type=int, default=0)
    preview.add_argument('--start', type=int, default=0)
    preview.add_argument('--count', type=int)
    preview.add_argument('--max-pose-gap-s', type=float)
    preview.add_argument('--spacing', type=float, default=0.5, help='局部三维网格间距，单位 mm')
    preview.add_argument('--plus', type=Path, default=DEFAULT_PLUS)
    preview.add_argument('--slicer', type=Path, required=True, help='3D Slicer 可执行文件')
    preview.add_argument('--out', type=Path)
    scene = commands.add_parser('scene', help='用 3D Slicer 打包可直接打开的灰度、分割与 STL 叠加场景')
    scene.add_argument('run', type=Path)
    scene.add_argument('--structures', type=Path, help='segment 或 fuse 的组织输出目录')
    scene.add_argument('--slicer', type=Path, required=True, help='3D Slicer 可执行文件')
    scene.add_argument('--out', type=Path)
    seg = commands.add_parser('segment', help='从同网格的 Slicer/模型二值 mask 导出组织 STL')
    seg.add_argument('run', type=Path, help='含覆盖掩膜的重建运行目录')
    seg.add_argument('--mask', action='append', required=True, metavar='NAME=FILE', help=', '.join(LABELS))
    seg.add_argument('--source', required=True, help='标注人员/方法或模型及版本')
    seg.add_argument('--slicer', type=Path, help='同时生成多掩膜 Slicer 场景和三维总览图')
    seg.add_argument('--out', type=Path)
    for sub in (commands.choices['demo'], seg, fuse):
        sub.add_argument('--reduction', type=float, default=0., help='拓扑保持简化的目标删面比例 [0,1)')
    args = parser.parse_args()
    if args.action == 'ct':
        return ct_cli.run(args, ct_parser)
    if args.action == 'ct-import':
        return ct_import.run(args, import_parser)
    if args.action == 'select-frames':
        from .selection import ZERO_DEGREE_SWEEPS, select_frames
        out = args.out or output_path('selection')
        sources = [(args.directory / name, sweep_id, 0) for name, sweep_id in ZERO_DEGREE_SWEEPS]
        result = select_frames(sources, out)
        print(f"{out / 'manifest.json'} | {result['total']} frames | {result['valid_pose']} valid | "
              f"{result['holdout']} held out | {result['candidates']} candidates")
        return
    if args.action == 'review-frames':
        from .review import build_review
        print(build_review(args.selection, args.directory, args.predictions, args.out or output_path('review')))
        return
    if args.action == 'review-stills':
        from .stills import review_stills
        print(review_stills(args.selection, args.directory, args.weights, args.out or output_path('stills')))
        return
    if args.action == 'import-annotations':
        from .evaluation import import_annotations
        print(import_annotations(args.template, args.reference, args.out))
        return
    if args.action == 'evaluate':
        from .evaluation import evaluate_predictions
        out = args.out or output_path('evaluation')
        result = evaluate_predictions(args.predictions, args.reference, out)
        print(f"{out / 'evaluation.json'} | {result['frames']} frames | "
              f"Dice {result['dice_micro']} | IoU {result['iou_micro']}")
        return
    if args.action == 'check-calibration':
        from .evaluation import check_calibration
        out = args.out or output_path('calibration-check')
        with h5py.File(args.input, 'r') as file:
            sweep = read_sweep(file, args.sweep, 0, None)
            result = check_calibration(sweep, read_json(args.calibration), args.points, out)
        print(f"{out / 'calibration_check.json'} | {result['point_count']} points | "
              f"RMS {result['rms_error_mm']:.3f} mm | max {result['max_error_mm']:.3f} mm")
        return
    if args.action == 'export':
        from .delivery import export_package
        out = (args.out or output_path('delivery')).resolve()
        delivery = export_package(args.run, args.structures, out)
        if args.slicer:
            run_slicer(args.slicer, 'scene', out, out, out / 'scene')
            run_slicer(args.slicer, 'verify', out)
            metadata = read_json(delivery)
            metadata['scene'] = 'scene/scene.mrb'
            metadata['scene_verification'] = 'scene-reopen.json'
            write_json(delivery, metadata)
        print(delivery)
        return
    if args.action == 'demo' and args.ct_mask and not args.ct:
        parser.error('--ct-mask 需要同时提供 --ct')
    if args.action == 'reconstruct' and args.selection:
        if args.holdout:
            parser.error('--selection 已指定留出帧，不能另设 --holdout')
    if args.action == 'demo' and args.fuse_labels and args.ct and not args.ct_mask:
        parser.error('CT 标签融合需要 --ct-mask NAME=FILE')
    if not 0 <= getattr(args, 'reduction', 0.) < 1:
        parser.error('删面比例须在 [0,1)')
    if args.action == 'predict':
        import torch
        from .nodule import predict_sweep
        device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
        with h5py.File(args.input, 'r') as file:
            sweep = read_sweep(file, args.sweep, args.start, args.count)
            predict_sweep(sweep, args.weights, args.out or output_path('predict'), digest(args.input), device)
        return
    if args.action == 'fuse':
        print(fuse_run(args.run, args.predictions, args.out or output_path('fuse'), args.reduction))
        return
    if args.action == 'preview':
        from .preview import preview

        out = (args.out or output_path('preview')).resolve()
        local_digest = digest(args.input)
        with TemporaryDirectory(prefix='ultrasound-slicer-') as temp:
            transfer = Path(temp) / 'frames.npz'
            with h5py.File(args.input, 'r') as file:
                sweep = read_sweep(file, args.sweep, args.start, args.count, args.max_pose_gap_s)
                preview(sweep, args.predictions, out, transfer, local_digest, args.spacing, args.plus.resolve())
            run_slicer(args.slicer, 'preview', out, transfer)
        print(out / 'slicer_3d' / 'scene.mrb')
        print(out / 'slicer_frames' / 'frame_review.mrb')
        return
    if args.action == 'scene':
        out = (args.out or output_path('scene')).resolve()
        if args.structures:
            structures = args.structures.resolve()
        else:
            manifest = read_json(args.run / 'manifest.json')
            structures = (args.run / manifest.get('structures', 'structures/structures.json')).resolve().parent
        run_slicer(args.slicer, 'scene', args.run.resolve(), structures, out)
        print(out / 'scene.mrb')
        return
    if args.action == 'segment':
        out = args.out or args.run / output_path('structures').name
        masks = dict(m.split('=', 1) for m in args.mask)
        manifest = read_json(args.run / 'manifest.json')
        if manifest['status'] not in ('passed', 'uncalibrated_local_preview'):
            parser.error('需要已完成的 PLUS 体或明确标记的局部预览')
        export_masks(args.run, masks, args.source, out, branch='B', reduction=args.reduction,
                     coordinate_frame=manifest.get('coordinate_frame', 'W'))
        print(out)
        if args.slicer:
            scene_out = out.resolve() / 'scene'
            run_slicer(args.slicer, 'scene', args.run.resolve(), out.resolve(), scene_out)
            print(scene_out / 'scene.mrb')
            print(scene_out / 'overview.png')
        return
    out = args.out or output_path(args.action)
    options = {}
    if args.action == 'reconstruct':
        options['selection'] = args.selection
    if args.action != 'inspect':
        exe = Path(shutil.which(str(args.plus)) or args.plus).resolve()
        options.update(spacing=args.spacing, plus=exe, holdout_count=args.holdout)
    if args.action == 'demo':
        import numpy as np
        try:
            sweep, truth = synthetic_sweep(args.count, args.ct, sampling=args.sampling, seed=args.seed,
                                           ct_mask=args.ct_mask)
        except (ValueError, RuntimeError) as exc:
            parser.error(str(exc))
        calibration = dict(source='synthetic construction: E, P and I axes coincide',
                           T_E_from_P=np.eye(4).tolist(), T_P_from_I=np.eye(4).tolist())
        run(out, sweep, calibration, **options, reference=truth,
            reduction=args.reduction, fuse_labels=args.fuse_labels)
    else:
        check_path = getattr(args, 'calibration_check', None)
        selection_path = options.get('selection')
        if check_path and not (selection_path and args.calibration):
            parser.error('--calibration-check 需同时指定 --selection 和 --calibration')
        if selection_path and args.calibration and not check_path:
            parser.error('冻结清单实拍重建须提供 --calibration-check 验收报告')
        calibration = read_json(args.calibration) if args.calibration and not check_path else None
        if calibration and 'bindings' in calibration:
            parser.error('带来源绑定的标定请使用 --selection 和 --calibration-check，勿直接套用单段外参')
        file_hash = digest(args.input)
        with h5py.File(args.input, 'r') as file:
            sweep = read_sweep(file, args.sweep, args.start, args.count, args.max_pose_gap_s)
            if check_path:
                from .plus_calibration import checked_sweep
                try:
                    sweep, calibration = checked_sweep(sweep, file_hash, selection_path, args.calibration, check_path)
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    parser.error(f'实拍标定核验失败：{exc}')
            run(out, sweep, calibration, **options, inspect=args.action=='inspect', digest=file_hash)
        if args.action == 'reconstruct' and not calibration:
            parser.exit(2, '已导出同步结果。真实体重建需要 --calibration 提供末端至图像的固定变换。\n')


if __name__ == '__main__':
    main()
