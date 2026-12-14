# 验证与 3D Slicer 对照

在项目根目录运行 `python -m unittest discover -s tests`。使用 `python -m ultrasound --help` 查看全部命令。`python -m ultrasound ct` 负责 CT 重建与几何评估，`python -m ultrasound ct-import` 负责 ZIP 导入。

## CT 重建和外部网格对照

```powershell
python -m ultrasound ct --mode interp --synthetic --case-id unit --self-check
python -m ultrasound ct --mode compare --case-id thyroid_trial --branch interp --slicer-reference-dir data/thyroid_ct/thyroid_trial --slicer-coord-system ras
```

第一条用同源掩膜检查重建保真度。第二条读取已有 `outputs/thyroid_trial/interp/`，以外部 Slicer 网格为参考；没有对应参考的器官标为 `missing_reference`。Overlap Rate 的分母是所用参考的体积。CT 输出 STL 在 3D Slicer 中按 RAS 加载；超声场景按各自清单中的坐标约定加载。

同源算法对照使用同一份二值掩膜。在 Slicer 中生成 Closed surface，记录平滑参数和导出坐标系。程序在同一 RAS 体素网格上比较封闭网格，或将 CT 同网格的掩膜基准按最近邻采样到该网格。终端给出体积覆盖率、Dice 和 IoU。 [Slicer Segmentations](https://slicer.readthedocs.io/en/latest/user_guide/modules/segmentations.html) [VTK 体素化](https://vtk.org/doc/nightly/html/classvtkPolyDataToImageStencil.html)

## 用 CT 标注验证带位姿切片还原

```powershell
python -m ultrasound demo --ct data/thyroid_ct/thyroid_trial/ct.nii.gz --ct-mask thyroid=data/thyroid_ct/thyroid_trial/masks/thyroid_gland.nii.gz --count 51 --method linear
python -m ultrasound benchmark --ct data/thyroid_ct/thyroid_trial/ct.nii.gz --ct-mask thyroid=data/thyroid_ct/thyroid_trial/masks/thyroid_gland.nii.gz --scenarios nonuniform --count 31 --plus data/ultrasound/plus-2.9.0/bin/VolumeReconstructor.exe
```

`--ct-mask` 接收与 CT 同网格的单个二值标注。程序按器官包围盒定位扫查，用线性插值取 CT 灰度、最近邻取切片标签，再根据位姿重建。省略 `--ct-mask` 保留原有的 CT 灰度实验。输出默认写入 `outputs/ultrasound/` 下的新目录。

在 `fused_A/fusion.json` 的 `ct_reference` 中，`full_grid` 以重建网格上的全部参考前景为准，`observed` 仅评价标签已覆盖区域。`reference_coverage` 为观测到的参考前景数除以该网格的参考前景总数。它衡量同源 CT 标注的几何还原能力，不代表真实超声分割精度。

`benchmark` 留出中间一帧，在 `comparison.csv` 汇总四种方法。灰度误差用 `reference_mae_common` 比较相同的观测区域。启用 `--plus` 后，PLUS 提供 B 分支灰度和覆盖范围；`branch_b_` 的标签指标来自本项目在该范围内的概率融合。

## 2026-12-02 实测记录

`slicer_to_model` 环境用 TotalSegmentator 2.18.0 和 PyTorch 2.14.1+cu130 在 RTX 4060 Laptop GPU 上运行 `total` 任务。首次运行下载了官方权重，分割子进程用时 443.6 秒，含下载和写出掩膜。`manifest.json` 记录 `missing_classes` 为空，五个输出均为 `model_prediction`。甲状腺和左右颈总动脉为 `ok`，气管和食管为 `truncated`。十份 STL 回读通过，两个截断器官的表面保留开边。[当前自动分割清单](../outputs/thyroid_trial/totalseg/manifest.json)。旧 `stl_002/stl_overlap.csv` 属于历史编号目录，当前工作区未保留。

用 `thyroid_trial` 的同一份 HaN-Seg 甲状腺掩膜评估各组网格。体积误差按 STL 实体体积相对原生掩膜计算，Dice、IoU 和相对掩膜的表面距离使用 0.5 mm RAS 评估网格。各组 `stl_overlap.csv` 的 ASSD 和 HD95 使用 `after / before` 网格表面作为对比。

| 甲状腺网格 | 体积误差 | Dice | IoU | ASSD (mm) | HD95 (mm) |
|---|---:|---:|---:|---:|---:|
| 原生 SDF | −1.48% | 95.82% | 91.98% | 0.166 | 0.500 |
| 原生网格 + 0.8 mm 平滑 | −4.31% | 94.09% | 88.84% | 0.225 | 0.707 |
| 0.5 mm 插值 + 0.8 mm 平滑 | −5.28% | 93.38% | 87.58% | 0.251 | 0.707 |
| 0.5 mm 插值，关闭平滑 | −1.72% | 95.76% | 91.87% | 0.164 | 0.500 |

0.8 mm 平滑下，自动分割的左右颈总动脉 STL 体积误差分别为 −9.61% 和 −11.04%。纯插值对照使用 `--smooth-sigma-mm 0`，便于观察体积变化。对真实甲状腺和食管的局部 SDF，线性插值均在所在网格单元的采样值范围内，三次样条在同样的输出格点上最大过冲分别为 0.692 mm 和 0.831 mm，因此实现采用线性插值。

在 `1 × 1 × 4 mm` 解析球体模中，两组均用 0.8 mm 高斯标准差。启用插值后，三角面从 4,184 增至 32,776，位于原 CT 层间中面上的共面三角形面积占比从 0.923% 降至 0.268%。关闭平滑时，同一指标从 5.360% 变为 5.308%，原有平坦层阶大部分仍在。

在 3D Slicer 5.12.4 中加载两份缓存 CT 和 RAS 网格。CT 的 IJK→RAS 仿射与缓存清单在 `1e-4` 容差内一致，各网格顶点均位于 CT 范围内。轴位、冠状位和矢状位叠加图核对了甲状腺原生与纯插值轮廓，以及自动分割衍生的五个器官表面。当时的 `stl_006`、`stl_002` 叠加图属于历史编号目录，当前工作区未保留。

26 项单元测试全部通过，覆盖旋转网格球心、半径和体积、4 mm 层距加密、零值边界裁剪和真实视野截断行为。`--fast` 参数及分割子进程失败和中断提示通过模拟核查。

## 2026-11-23 实测记录

以下为上一版参数配置的历史记录。

环境：Windows x64，独立 Conda `slicer_to_model`，Python 3.11.16；算法库版本见 `environment.yml`。`pip check` 无依赖冲突；9 项 `unittest` 均通过。下表来自本机重建后的网格回读，比较间距时使用线性插值，阈值 0，未应用去噪/开闭/连通域筛选。`smooth` 为 20 次 Taubin，pass band 0.1；仅 native 另记录约 40% 的减面。

| 采样 | 网格 | 顶点 | 面数 | 面积 mm² | 体积 mm³ | 有符号体积误差 | 中点误差 mm | 整次运行 s |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| native | raw | 5,338 | 10,672 | 3434.11 | 14348.80 | +0.16% | 0.160 | 4.38 |
| native | smooth | 5,338 | 10,672 | 3093.84 | 14345.82 | +0.14% | 0.063 | 4.38 |
| native | simplified | 3,203 | 6,402 | 3101.14 | 14355.83 | +0.21% | 0.063 | 4.38 |
| iso-08 | raw | 6,850 | 13,696 | 3405.72 | 14443.56 | +0.82% | 0.127 | 1.70 |
| iso-08 | smooth | 6,850 | 13,696 | 3143.44 | 14442.96 | +0.82% | 0.123 | 1.70 |
| iso-15 | raw | 1,950 | 3,896 | 3255.11 | 14183.86 | -0.99% | 0.581 | 1.62 |
| iso-15 | smooth | 1,950 | 3,896 | 2995.82 | 14180.34 | -1.01% | 0.612 | 1.62 |

- 四组共回读 18 个 STL/PLY 和 8 张 PNG；检查面数、面积、体积和包围盒，并核对 NIfTI、NumPy 与 0/1 掩膜。原始合成 NIfTI 的 SHA-256 在重建前后未变。
- 相同掩膜导出后再次读入，0/1 数组与网格三角连接均相同；STL 和 PLY 顶点的最大位置差均为 `7.63e-6 mm`。两次 NIfTI 序列化产生很小的方向矩阵舍入，故不以 STL 字节哈希相等作为几何验收条件。
- 独立 3 张合成 DICOM 端到端试跑：验证 rescale 后范围 −1000 至 −800，分割得到 144 个前景体素，生成并回读封闭 STL，输入文件逐字节未变。这不是设备 CT 数据。
- 在本机完成 TkAgg 三面板 / 三滑块与 VTK 交互窗口的启动和渲染检查；未对真实 CT、Enhanced DICOM、倾斜机架或实际 Slicer 网格跑对比。

解释：对该体模，0.8 mm 重采样增加了三角面数，但并未比原始采样更接近解析体积；Taubin 的变化主要体现在表面积。结论只适用于这套输入与参数，不能推及真实骨组织。
