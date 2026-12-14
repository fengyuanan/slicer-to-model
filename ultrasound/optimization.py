from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import SimpleITK as sitk


@dataclass(frozen=True)
class PlusBaseline:
    """PLUS 灰度和同网格掩膜，物理几何从图像读取，单位为 mm。

    interpolation_support 标记累积权重为正的体素。direct_samples 标记已确认的
    直接采样范围，valid_region 记录上游提供的灰度有效范围。缺少后两项时传 None。
    coordinate_system 由上游提供，用于标识物理坐标系。
    accumulation_weight 保留 PLUS 原始累积权重，direct_sampling_estimate
    单独保留像素中心落入体素的估计，不能据此填写真实有效范围。
    """

    grayscale: sitk.Image
    interpolation_support: sitk.Image
    coordinate_system: str
    direct_samples: sitk.Image | None = None
    valid_region: sitk.Image | None = None
    accumulation_weight: sitk.Image | None = None
    direct_sampling_estimate: sitk.Image | None = None

    def __post_init__(self):
        if self.grayscale.GetDimension() != 3 or self.grayscale.GetNumberOfComponentsPerPixel() != 1:
            raise ValueError('PLUS 灰度体须为三维单通道图像')
        if not self.coordinate_system.strip():
            raise ValueError('须提供 PLUS 物理坐标系标识')
        for name, mask in (
            ('interpolation_support', self.interpolation_support),
            ('direct_samples', self.direct_samples),
            ('valid_region', self.valid_region),
            ('accumulation_weight', self.accumulation_weight),
            ('direct_sampling_estimate', self.direct_sampling_estimate),
        ):
            if mask is None and name != 'interpolation_support':
                continue
            if (mask is None or mask.GetNumberOfComponentsPerPixel() != 1
                    or not self.grayscale.IsSameImageGeometryAs(mask, 0., 0.)):
                raise ValueError(f'{name} 须为与 PLUS 灰度体同网格的单通道图像')


@dataclass(frozen=True)
class OptimizationResult:
    baseline: PlusBaseline
    prediction_mask: sitk.Image
    enabled: bool
    skip_reason: str


def optimize(baseline: PlusBaseline, *, enabled=False, model_trained=False) -> OptimizationResult:
    """首轮直通复用上游图像，输出同网格的空预测区和跳过原因。"""
    if not enabled:
        reason = 'disabled'
    elif not model_trained:
        reason = 'untrained'
    else:
        # 首轮可接收上游的训练状态，权重加载和推理留待权重格式确定后接入。
        reason = 'no_valid_weights'

    prediction = sitk.Image(baseline.grayscale.GetSize(), sitk.sitkUInt8)
    prediction.CopyInformation(baseline.grayscale)
    return OptimizationResult(baseline, prediction, enabled, reason)


@dataclass(frozen=True)
class PlusRun:
    baseline: PlusBaseline
    manifest: dict
    files: dict[str, Path]


def image_grid(image):
    return dict(size_xyz=list(image.GetSize()), origin_xyz_mm=list(image.GetOrigin()),
                spacing_xyz_mm=list(image.GetSpacing()),
                direction=np.asarray(image.GetDirection()).reshape(3, 3).tolist())


def load_plus_run(manifest_path) -> PlusRun:
    """读取 B 独立重建清单及原件，严格核对实际网格、覆盖口径和帧划分。

    direct_sampling 仅进入 direct_sampling_estimate。真实有效范围和已确认
    直接观测保持 None。清单里的 observation 和 calibration 原样保留供回查。
    """
    path = Path(manifest_path).resolve()
    manifest = json.loads(path.read_text(encoding='utf-8'))
    plus = manifest['plus']
    if (manifest['status'] != 'passed' or not manifest['run_id'] or not manifest['source']
            or not manifest['calibration'].get('source') or not plus['version']):
        raise ValueError('PLUS 清单缺少成功状态、运行标识、来源、标定来源或版本')
    observation = plus['observation']
    if not all(observation.get(key) for key in ('interpolation_support', 'direct_sampling', 'limitation')):
        raise ValueError('PLUS 清单须声明插值支撑、直接采样估计及其限制')
    files = {name: path.parent / value for name, value in plus['files'].items()}
    files.update(manifest=path, frame_transforms=path.parent / manifest['frame_transforms'])
    images = {name: sitk.ReadImage(str(files[name])) for name in
              ('grayscale', 'weight', 'interpolation_support', 'direct_sampling')}
    grid = plus['grid']
    baseline = PlusBaseline(images['grayscale'], images['interpolation_support'], grid['reference_frame'],
                            accumulation_weight=images['weight'],
                            direct_sampling_estimate=images['direct_sampling'])
    if grid['units'] != 'mm' or grid['array_order'] != 'zyx':
        raise ValueError('PLUS 网格须声明 mm 单位及 zyx 数组顺序')
    actual_grid = image_grid(baseline.grayscale)
    if actual_grid != {key: grid[key] for key in actual_grid}:
        raise ValueError('PLUS 实际网格与清单网格不一致')
    arrays = {name: sitk.GetArrayViewFromImage(image) for name, image in images.items()}
    if not np.isfinite(arrays['grayscale']).all():
        raise ValueError('PLUS 灰度包含非有限值')
    if not np.isfinite(arrays['weight']).all() or (arrays['weight'] < 0).any():
        raise ValueError('PLUS 累积权重须有限且非负')
    for name in ('interpolation_support', 'direct_sampling'):
        if not np.isin(arrays[name], (0, 1)).all():
            raise ValueError(f'{name} 须为二值掩膜')
    if not np.array_equal(arrays['interpolation_support'], arrays['weight'] > 0):
        raise ValueError('插值支撑与正 PLUS 累积权重不一致')

    used, holdout = manifest['used_frames'], manifest['holdout_frames']
    all_ids = used + holdout
    if (len(set(all_ids)) != len(all_ids)
            or any(type(i) is not int or not 0 <= i < manifest['source_frames'] for i in all_ids)
            or not used or plus['fused_frames'] != len(used) or plus['sequence_frames'] != len(used)):
        raise ValueError('PLUS 使用帧、留出帧或实际融合帧数不一致')
    with np.load(files['frame_transforms'], allow_pickle=False) as transforms:
        if (not np.array_equal(transforms['frame_id'][transforms['selected']], used)
                or not np.array_equal(transforms['frame_id'][transforms['holdout']], holdout)
                or np.any(transforms['selected'] & transforms['holdout'])
                or not np.all(transforms['valid_pose'][transforms['selected']])):
            raise ValueError('PLUS 帧变换记录与清单划分不一致')
    # 帧划分同时核对实际 PLUS 序列头，避免仅清单与变换档案彼此一致。
    header = {}
    with files['sequence'].open('rb') as stream:
        for line in stream:
            key, separator, value = line.decode('ascii').strip().partition(' = ')
            if not separator:
                continue
            header[key] = value
            if key == 'ElementDataFile':
                break
    sequence_ids = [int(header[f'Seq_Frame{i:04d}_SourceFrameId']) for i in range(len(used))]
    if sequence_ids != used or int(header['DimSize'].split()[-1]) != len(used):
        raise ValueError('PLUS 序列源帧与清单划分不一致')
    return PlusRun(baseline, manifest, files)


def file_record(path, relative_to):
    with path.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    return dict(path=Path(os.path.relpath(path, relative_to)).as_posix(), sha256=digest,
                bytes=path.stat().st_size)


def verify_plus_passthrough(manifest_path, output_dir) -> Path:
    """在 B 原件上实跑三种跳过状态，保存预测掩膜和相对路径/SHA-256 交接记录。

    output_dir 须为新目录。前两种状态关闭网络或声明未训练，第三种仅模拟
    上游已训练标志，实际均未加载权重。返回 verification.json 的绝对路径。
    """
    run = load_plus_run(manifest_path)
    out = Path(output_dir).resolve()
    inputs = {name: file_record(path, out) for name, path in run.files.items()}
    baseline = run.baseline
    fields = ('grayscale', 'interpolation_support', 'accumulation_weight', 'direct_sampling_estimate')
    original = {name: sitk.GetArrayFromImage(getattr(baseline, name)) for name in fields}
    grid = image_grid(baseline.grayscale)
    support = original['interpolation_support'] != 0
    direct = original['direct_sampling_estimate'] != 0
    counts = dict(total_voxels=int(support.size), interpolation_support_voxels=int(support.sum()),
                  direct_sampling_estimate_voxels=int(direct.sum()),
                  support_only_voxels=int((support & ~direct).sum()),
                  direct_only_voxels=int((direct & ~support).sum()),
                  neither_source_voxels=int((~support & ~direct).sum()),
                  nonzero_grayscale_without_positive_weight_voxels=int(
                      ((original['grayscale'] != 0) & ~support).sum()))
    declared_counts = run.manifest['plus']['observation']
    for key, measured in counts.items():
        declared_key = {'direct_sampling_estimate_voxels': 'direct_sampling_voxels',
                        'neither_source_voxels': 'unknown_voxels'}.get(key, key)
        if declared_key in declared_counts and measured != declared_counts[declared_key]:
            raise ValueError(f'PLUS 来源计数与清单不一致 {key}')
    out.mkdir(parents=True, exist_ok=False)
    cases = []
    for enabled, trained, reason in ((False, False, 'disabled'), (True, False, 'untrained'),
                                      (True, True, 'no_valid_weights')):
        result = optimize(baseline, enabled=enabled, model_trained=trained)
        if result.skip_reason != reason or result.baseline is not baseline:
            raise ValueError(f'{reason} 未原样返回 PLUS 基线')
        for name in fields:
            image = getattr(result.baseline, name)
            current = sitk.GetArrayViewFromImage(image)
            if (current.dtype != original[name].dtype or current.tobytes() != original[name].tobytes()
                    or image_grid(image) != grid):
                raise ValueError(f'{reason} 改变了 {name} 的体素或网格')
        if (result.baseline.direct_samples is not None or result.baseline.valid_region is not None
                or result.baseline.coordinate_system != run.manifest['plus']['grid']['reference_frame']):
            raise ValueError(f'{reason} 改变了未知观测状态或坐标系')
        prediction_path = out / f'prediction_{reason}.mha'
        sitk.WriteImage(result.prediction_mask, str(prediction_path), True)
        prediction = sitk.ReadImage(str(prediction_path))
        if (image_grid(prediction) != grid or prediction.GetPixelID() != sitk.sitkUInt8
                or np.any(sitk.GetArrayViewFromImage(prediction))):
            raise ValueError(f'{reason} 预测掩膜回读的网格、类型或空预测区不符')
        cases.append(dict(enabled=enabled, model_trained=trained, weights_loaded=False, skip_reason=reason,
                          voxel_bytes_unchanged=True, provenance_unchanged=True, grid_unchanged=True,
                          prediction_voxels=0, baseline_files={key: inputs[key] for key in
                          ('grayscale', 'weight', 'interpolation_support', 'direct_sampling')},
                          prediction_mask=file_record(prediction_path, out)))
    if inputs != {name: file_record(path, out) for name, path in run.files.items()}:
        raise ValueError('验证期间 PLUS 输入文件发生变化')
    manifest = run.manifest
    report = dict(status='passed', source_run_id=manifest['run_id'], inputs=inputs,
                  source=manifest['source'], calibration=manifest['calibration'],
                  plus_version=manifest['plus']['version'], settings=manifest['plus']['settings'],
                  grid={**grid, 'reference_frame': baseline.coordinate_system, 'units': 'mm', 'array_order': 'zyx'},
                  split={key: manifest[key] for key in ('source_frames', 'used_frames', 'holdout_frames')},
                  observation=manifest['plus']['observation'], measured=counts,
                  valid_region=None, confirmed_direct_samples=None,
                  validity_reason='真实有效性未提供，直接采样图仅为像素中心最近体素分配估计',
                  model_state_note='model_trained 为调用方状态测试值，三种状态均未加载权重或推理',
                  source_files_unchanged=True, cases=cases)
    report_path = out / 'verification.json'
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return report_path
