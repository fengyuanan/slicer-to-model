from dataclasses import dataclass

import SimpleITK as sitk


@dataclass(frozen=True)
class PlusBaseline:
    """PLUS 灰度和同网格掩膜，物理几何从图像读取，单位为 mm。

    interpolation_support 标记累积权重为正的体素。direct_samples 标记已确认的
    直接采样范围，valid_region 记录上游提供的灰度有效范围。缺少后两项时传 None。
    coordinate_system 由上游提供，用于标识物理坐标系。
    """

    grayscale: sitk.Image
    interpolation_support: sitk.Image
    coordinate_system: str
    direct_samples: sitk.Image | None = None
    valid_region: sitk.Image | None = None

    def __post_init__(self):
        if self.grayscale.GetDimension() != 3 or self.grayscale.GetNumberOfComponentsPerPixel() != 1:
            raise ValueError('PLUS 灰度体须为三维单通道图像')
        if not self.coordinate_system.strip():
            raise ValueError('须提供 PLUS 物理坐标系标识')
        for name, mask in (
            ('interpolation_support', self.interpolation_support),
            ('direct_samples', self.direct_samples),
            ('valid_region', self.valid_region),
        ):
            if mask is None and name != 'interpolation_support':
                continue
            if (mask is None or mask.GetNumberOfComponentsPerPixel() != 1
                    or not self.grayscale.IsSameImageGeometryAs(mask, 0., 0.)):
                raise ValueError(f'{name} 须为与 PLUS 灰度体同网格的单通道掩膜')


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
