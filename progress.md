# 甲状腺超声三维重建进度

## 2026-12-10 自适应插值实现

已增加 `kernel` 固定核、`adaptive` 自适应核、逐帧累积状态、统一 JSON 配置、核特征重放、消融与输入顺序实验入口。已补齐组合外参、独立空间点检查、二维人工掩膜评价和相对路径交付包。命令和数据格式见 [README](README.md)。

修改前 41 项测试通过。修改前后 61 帧线性 A/B 对照中的灰度、权重、加权和与覆盖数组逐元素相同，记录见 [回归比较](outputs/next-stage-20261210-220723/regression-comparison.json)。首轮 31 帧非均匀解析体模的结节 Dice 从线性 0.9032 提高到自适应 0.9327，共同区灰度 MAE 从 0.2687 增至 0.6721。五类场景共 35 组消融实验已完成，配置与日志见 [实验目录](outputs/next-stage-20261210-220723/ablation/)。

真实 TUM 外参、同批人工掩膜、实体采集和规划组最终接口仍待落实。下列段落保留 2026-12-03 的历史记录。

更新于 2026-12-03。合成仿体已打通从带位姿的二维切片到三维灰度体、结节掩膜、STL 和 3D Slicer 场景的流程。实拍 TUM 甲状腺仿体已完成一个 sweep 的位姿同步、二维结节预测、局部三维预览和逐帧复核场景。经标定的三维重建仍待探头外参。[当前技术路线](记忆存档.md) · [打开合成结节融合场景](outputs/ultrasound/phantom-fused-slicer/scene.mrb) · [查看四视图](outputs/ultrasound/phantom-fused-slicer/overlay.png)

## 真实 TUM 仿体做到了哪一步

| 环节 | 实际结果 | 数据与记录 |
| --- | --- | --- |
| 数据导入 | 固定版本 `28f60de570f7faba418cc97920d01141ad6258a7` 的 `transverse_scan_2.hdf5` 共 1,134 帧，源文件 4,196,466,688 字节。本地提取第 0 段的 261 帧 B-mode、图像几何、发射时序和位姿，文件为 47,544,083 字节。源数据许可 CC BY 4.0，源文件与本地子集的 SHA-256 见清单。 | [10 帧试读](outputs/ultrasound/tum-first10/manifest.json) · [完整 sweep 清单](outputs/ultrasound/tum-sweep0-poses/manifest.json) |
| 时间与位姿 | 用每帧首次发射定义帧时刻，按起始偏移对齐位姿时间，再做平移线性插值和旋转 SLERP。图像覆盖 0–16.3172 s，首个位姿在 0.3879 s。260/261 帧有效，第 0 帧标为 `outside_pose_range`，其位姿保留 `NaN`。NPZ 含原始帧号、有效标志、`translation_mm`、`rotation_xyzw` 和 `T_W_from_E`。 | [逐帧位姿 NPZ](outputs/ultrasound/tum-sweep0-poses/frame_transforms.npz) · [末端轨迹图](outputs/ultrasound/tum-sweep0-poses/end_effector_trajectory.png) |
| 二维结节预测 | 在原始 593 行 × 379 列图像上从第 10 行（从 0 起算）开始取有效区域，逐帧预测映射回原图。TN3K 训练的 ResNet34 U-Net 在 CUDA 上处理了 261 帧，阈值 0.6 下有 163 帧出现候选。这一计数以帧为单位。模型权重 `nihal4/lgpm-thyroid-artifacts` 的 revision 为 `e3ff1a4690e22efef50ed489d4f77eced3197ea8`，许可 CC BY-NC 4.0。此 sweep 缺少逐像素参考标注，精度待评估。 | [预测元数据](outputs/ultrasound/tum-sweep0-nodules/prediction.json) · [二维叠加预览](outputs/ultrasound/tum-sweep0-nodules/frame_review.png) · [逐帧概率](outputs/ultrasound/tum-sweep0-nodules/predictions.h5) |

真实数据当前状态为 `awaiting_extrinsic_calibration`。要把某个像素放入三维空间，先由原图的列、行和像素间距求出图像坐标 `p_I`，再按列向量计算 `p_W = T_W_from_E(t) @ T_E_from_P @ T_P_from_I @ p_I`，长度单位为 mm。文件中的位姿属性提到换能器尖端，仍需结合采集方的坐标定义确定其对应的坐标架，以及探头与 B-mode 图像之间的固定关系。现有轨迹图展示同步的位姿。真实切片所在平面须待这些关系确定。供应商 B-mode 灰度目前仅用于定性查看。[坐标与位姿字段](outputs/ultrasound/tum-sweep0-poses/manifest.json)

## TUM 实拍仿体的 Slicer 场景

- **局部三维预览。** 将 260 帧有效位姿的平移投影到首末有效位姿定义的扫查轴，按切片互相平行且垂直于扫查轴的近似，融合到 78 × 119 × 100、间距 0.5 mm 的网格。场景含三正交灰度切片、覆盖掩膜、结节候选掩膜和 STL。候选表面可见分层和断裂，几何和体积仍待标定与独立参考验证。[三维场景](outputs/ultrasound/tum-sweep0-preview/slicer_3d/scene.mrb) · [四视图](outputs/ultrasound/tum-sweep0-preview/slicer_3d/overlay.png) · [局部坐标与几何假设](outputs/ultrasound/tum-sweep0-preview/manifest.json)
- **逐帧复核。** Sequence Browser 按原始帧号同步显示 261 帧原始 B-mode 和阈值 0.6 的橙色候选轮廓。默认打开第 200 帧。第 0 帧在此保留，只有三维融合跳过该帧。[逐帧场景](outputs/ultrasound/tum-sweep0-preview/slicer_frames/frame_review.mrb)

在 3D Slicer 5.12.4 中分别重开两份场景。三维预览中候选掩膜落在观察范围内，STL 与掩膜在局部坐标中对齐。逐帧场景切换到第 195 帧和第 177 帧时，原图和掩膜均与源 HDF5 中的原图和阈值化预测逐像素一致，候选像素分别为 41,099 和 0。两项检查验证了导出和场景内对齐。该 sweep 尚缺整腺体掩膜、同批人工参考和探头外参。

## 三维灰度 A/B 对照

A 将斜切片像素投到规则网格，累积灰度及其权重后求均值。最近邻把一个像素投给一个体素，线性模式按距离向相邻八个体素分配权重。B 使用 PLUS `VolumeReconstructor`，读取同一批有效切片和变换。表中各次 A/B 均使用 1 mm 等距网格、均值融合和关闭填洞的配置。覆盖率的分母为全部 102,600 个网格体素。A/B 的灰度差只在共同观察到的体素上计算。[A 实现](ultrasound/reconstruction.py) · [PLUS 接口](ultrasound/plus.py)

| 输入与融合方式 | 实际融合帧数 | 已观察体素 A / B | 共同体素数 | A/B 灰度 MAE | A / B 耗时 | 记录 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 解析仿体，最近邻 | 51/51 | 94,905 / 94,905 | 94,905 | 0（仿体灰度） | 0.146 / 0.364 s | [指标](outputs/ultrasound/phantom-nearest/comparison.csv) |
| 解析仿体，线性 | 60/61 | 97,413 / 96,543 | 96,543 | 0.000844（仿体灰度） | 0.696 / 0.528 s | [指标](outputs/ultrasound/phantom-linear-labels/comparison.csv) · [三视图](outputs/ultrasound/phantom-linear-labels/views.png) |
| 已知 CT 的斜切片，线性 | 60/61 | 97,356 / 96,543 | 96,543 | 0.387 HU | 0.882 / 0.327 s | [指标](outputs/ultrasound/ct-oblique-linear/comparison.csv) · [三视图](outputs/ultrasound/ct-oblique-linear/views.png) |

两组线性实验均留出第 30 帧（从 0 起算）。在 CT 试验中，以生成斜切片的同一 CT 为参考，A/B 在各自覆盖区的 MAE 为 10.554 / 10.760 HU。在留出帧可重采样的 2,565 / 2,520 个像素上，MAE 为 18.626 / 18.376 HU。表中耗时采用各分支记录的单次运行时间。A 的两份累加数组合计估算为 820,800 字节，进程峰值内存尚未实测。[CT 运行清单](outputs/ultrasound/ct-oblique-linear/manifest.json)

PLUS 官方脊柱仿体样例记录了 `2.9.0.f8011a0f`，成功融合 21/21 帧。该样例按官方配置执行了填洞。旧 CT 插值流程另有 `thyroid_trial` 的甲状腺与食管输出。超声使用独立的非规则切片融合模块，组织网格生成复用旧 CT 的 `field_mesh`。[PLUS 原始日志](outputs/ultrasound/plus-official-example/plus.log) · [旧 CT 运行清单](outputs/ultrasound/ct-regression/thyroid_trial/interp/manifest.json)

## 合成结节与 Slicer 交付

用解析球体在每张斜切片上生成标签，留出第 30 帧，其余 60 帧按灰度重建所用的逐帧变换和线性权重融合。在有概率贡献、且对应灰度分支也观察到的体素内，以 0.5 为阈值提取结节，再与同一观察区内按体素中心生成的解析真值比较。A、B 共用这套标签融合实现，两支在结节区域得到了相同结果。[A 融合记录](outputs/ultrasound/phantom-linear-labels/fused_A/fusion.json) · [B 融合记录](outputs/ultrasound/phantom-linear-labels/fused_B/fusion.json)

- **体积与重叠**　融合掩膜 106 mm³，解析参考 110 mm³，交集 104 mm³。以参考体积为分母的覆盖比例为 104/110 = **94.55%**。Dice 为 2 × 104/(106 + 110) = **96.30%**，体积差为 −3.64%。
- **空间误差**　与解析真值相比，HD95 为 1.00 mm，ASSD 为 0.101 mm，质心误差为 0.081 mm。该次导出关闭了网格平滑和简化。仿真用的 W 坐标中心、包围盒、单位和网格路径可直接从结构清单读取。[结构清单](outputs/ultrasound/phantom-linear-labels/fused_A/structures/structures.json) · [结节掩膜](outputs/ultrasound/phantom-linear-labels/fused_A/structures/nodule.mha) · [结节 STL](outputs/ultrasound/phantom-linear-labels/fused_A/structures/nodule.stl)
- **Slicer 场景**　用 3D Slicer 5.12.4 打包 A 路线灰度体、融合结节及观察范围。四视图中三个切面均有结节轮廓，掩膜与 STL 的各包围盒边界相差小于 0.000001 mm。W 数值按 LPS mm 存储，Slicer 中 RAS 显示为 `(-Wx, -Wy, Wz)`。另有含解析甲状腺及结节掩膜的参考场景，可与融合结果对照查看。[融合场景](outputs/ultrasound/phantom-fused-slicer/scene.mrb) · [几何记录](outputs/ultrasound/phantom-fused-slicer/slicer_geometry.json) · [解析真值场景](outputs/ultrasound/phantom-slicer-registered/scene.mrb)

## 命令与验证

以下 PowerShell 命令在项目根目录执行。环境记录为 Python 3.11.16、NumPy 2.4.6、SciPy 1.17.1、h5py 3.16.0、SimpleITK 2.5.8。此工作区没有 Git 元数据，运行清单中的 `git_commit` 为 `null`。

```powershell
$py = 'C:\Users\17981\anaconda3\envs\slicer_to_model\python.exe'
$plus = 'data/ultrasound/plus-2.9.0/bin/VolumeReconstructor.exe'
$slicer = 'D:\3D Slicer 5.12.4\Slicer.exe'
$sample = 'data/ultrasound/transverse2_sweep0.h5'
```

**实际执行记录。** 以下 `inspect`、`demo` 命令来自各运行清单的 `command` 字段，路径用上面的变量简写。所列输出目录已含原始结果。重新运行时省略 `--out` 即可自动生成新目录。

```powershell
& $py -m ultrasound inspect $sample --count 10 --out outputs/ultrasound/tum-first10
& $py -m ultrasound inspect $sample --sweep 0 --out outputs/ultrasound/tum-sweep0-poses
& $py -m ultrasound demo --count 51 --plus $plus --smooth-iterations 8 --reduction 0.25 --out outputs/ultrasound/phantom-nearest
& $py -m ultrasound demo --count 61 --method linear --holdout 1 --plus $plus --out outputs/ultrasound/phantom-linear-labels
& $py -m ultrasound demo --ct data/thyroid_ct/thyroid_trial/ct.nii.gz --count 61 --method linear --holdout 1 --plus $plus --out outputs/ultrasound/ct-oblique-linear
```

2026-12-03 实际运行了最终版定点测试，**5/5 通过**。覆盖单位变换与纯平移、SLERP 的 90° 旋转与米转毫米、裁剪像素经过两级外参后的坐标及逆变换、缺失帧两侧四元数符号连续性，以及八邻域权重、加权和与均值。[测试代码](tests/test_ultrasound.py)

```powershell
& $py -m unittest tests.test_ultrasound -v
```

**复现命令。** 以下参数按现有预测、融合和场景产物还原。第一行可单独重做真实扫查二维预测，其余命令复用已生成的解析仿体灰度体和逐帧标签，在新目录生成融合结果与场景。

```powershell
& $py -m ultrasound predict $sample --sweep 0 --device cuda --weights data/ultrasound/models/best_resnet34_seed42.pt

$demo = 'outputs/ultrasound/phantom-linear-labels'
$labels = 'outputs/ultrasound/fused-A-' + (Get-Date -Format yyyyMMdd_HHmmss_fff)
& $py -m ultrasound fuse $demo "$demo/analytic_nodule_frames.h5" --branch A --out $labels
& $py -m ultrasound scene $demo --branch A --structures "$labels/structures" --slicer $slicer
```

**实拍仿体场景复现。** 复用已有的逐帧预测，修复逐帧导出错误后，用下列命令加 `--out` 指向临时空目录，从输入完整重跑，成功生成两份 MRB。省略 `--out` 会在 `outputs/ultrasound` 下自动创建新运行目录。旧版 `scene` 入口也已实测成功导出场景。在 3D Slicer 中分别用 Add Data 加载场景，逐帧复核时用顶部 Sequences 工具条切换帧号。

```powershell
& $py -m ultrasound preview $sample outputs/ultrasound/tum-sweep0-nodules/predictions.h5 --slicer $slicer
```

## 失败记录与下一步

- **已解决的逐帧场景导出错误。** 第一次完整运行写出了三维场景。逐帧场景的节点名含 `>`，保存时该字符进入了 Windows 文件名，导致导出中止。修改节点名后，补导出的场景通过重开验证，随后完整命令也成功重跑。
- **已解决的 Slicer 导出错误。** 2026-12-02 首次尝试时主窗口为空，日志出现 `AttributeError: 'NoneType' object has no attribute 'setAttribute'`。后来载入 STL 时旧接口返回元组，出现 `AttributeError: 'tuple' object has no attribute 'SetName'`。当前 `scene` 入口启动带主窗口的 Slicer，脚本通过 `loadNodeFromFile` 显式指定 LPS 并取得模型节点。成功导出的场景与几何记录见上文。两份原始日志位于本机 `%LOCALAPPDATA%\Temp\Slicer`，文件名分别为 `Slicer_5.12.4_34645_20261202_231248_047.log` 和 `Slicer_5.12.4_34645_20261202_233710_333.log`。[场景导出实现](ultrasound/slicer_scene.py)
- **真实三维重建的前置条件。** 取得可追溯的末端、探头、图像坐标定义与外参，确认方向、单位和适用的探头安装方式后，写入含 `source`、`T_E_from_P` 和 `T_P_from_I` 的 JSON。届时使用以下命令重建同一 sweep，把已有 `predictions.h5` 融合到真实网格。当前尚无该 sweep 的三维结节体积或独立几何误差结果。
- **真实组织分割。** 在有人工参考的同一批仿体帧上核验二维结节候选，再报告分割误差。真实甲状腺、颈动脉、颈内静脉、气管、食管均待验证。有同网格的人工或模型掩膜时，可用 `segment` 入口逐类导出。网格覆盖掩膜中 `0` 表示未观察。

```powershell
# 取得真实标定后运行。$calibration 为该标定 JSON 的实际路径。
$run = 'outputs/ultrasound/tum-calibrated-' + (Get-Date -Format yyyyMMdd_HHmmss_fff)
& $py -m ultrasound reconstruct $sample --sweep 0 --calibration $calibration --method linear --plus $plus --out $run
& $py -m ultrasound fuse $run outputs/ultrasound/tum-sweep0-nodules/predictions.h5 --branch A
```
