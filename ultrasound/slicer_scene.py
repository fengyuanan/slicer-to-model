"""由超声 CLI 在 3D Slicer 内调用。"""
import json
from pathlib import Path
import traceback

import numpy as np
import qt
import slicer
import vtk
from PIL import Image, ImageDraw
from vtk.util.numpy_support import vtk_to_numpy


COLORS = {'thyroid': (0.25, 0.84, 0.76), 'nodule': (1.0, 0.58, 0.20),
          'carotid': (0.93, 0.26, 0.28), 'jugular': (0.35, 0.52, 0.98),
          'trachea': (0.80, 0.80, 0.85), 'esophagus': (0.82, 0.52, 0.88)}


def capture_view(view):
    view.forceRender()
    capture = vtk.vtkWindowToImageFilter()
    capture.SetInput(view.renderWindow())
    capture.ReadFrontBufferOff()
    capture.Update()
    data = capture.GetOutput()
    w, h, _ = data.GetDimensions()
    pixels = vtk_to_numpy(data.GetPointData().GetScalars()).reshape(h, w, -1)
    return Image.fromarray(pixels[::-1, :, :3])


def render_views(manager, output):
    panels = [('Axial', manager.sliceWidget('Red').sliceView()),
              ('Coronal', manager.sliceWidget('Green').sliceView()),
              ('Sagittal', manager.sliceWidget('Yellow').sliceView()),
              ('3D masks', manager.threeDWidget(0).threeDView())]
    sheet = Image.new('RGB', (1000, 750), '#181b20')
    draw = ImageDraw.Draw(sheet)
    for i, (name, view) in enumerate(panels):
        panel = capture_view(view)
        panel.thumbnail((500, 350))
        x, y = (i % 2) * 500, (i // 2) * 375
        sheet.paste(panel, (x + (500 - panel.width) // 2, y + 23))
        draw.text((x+8, y+4), name, fill='white')
    sheet.save(output)


def render_overview(manager, output, names, title):
    layout = manager.layout
    manager.setLayout(slicer.vtkMRMLLayoutNode.SlicerLayoutOneUp3DView)
    slicer.util.resetThreeDViews()
    slicer.app.processEvents()
    panel = capture_view(manager.threeDWidget(0).threeDView())
    sheet = Image.new('RGB', (panel.width, panel.height + 76), '#181b20')
    sheet.paste(panel, (0, 34))
    draw = ImageDraw.Draw(sheet)
    draw.text((12, 10), title, fill='white')
    x, y = 12, panel.height + 48
    for name in names:
        color = tuple(round(255 * value) for value in COLORS[name])
        draw.rectangle((x, y, x + 12, y + 12), fill=color)
        draw.text((x + 20, y), name, fill='white')
        x += 36 + int(draw.textlength(name))
    sheet.save(output)
    manager.setLayout(layout)
    slicer.app.processEvents()


def save_scene(run_path, structure_path, branch, output_path):
    run, structures, out = map(Path, (run_path, structure_path, output_path))
    out.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((run / 'manifest.json').read_text(encoding='utf-8'))
    preview = manifest['status'] == 'uncalibrated_local_preview'
    labels = json.loads((structures / 'structures.json').read_text(encoding='utf-8'))
    if labels['branch'] != branch:
        raise ValueError('所选灰度体与组织结果的分支不同')
    manager = slicer.app.layoutManager()
    manager.setLayout(slicer.vtkMRMLLayoutNode.SlicerLayoutFourUpView)
    gray = slicer.util.loadVolume(str(run / f'volume_{branch}.mha'))
    if preview:
        gray.SetName('TUM B-mode | uncalibrated local preview')
    coverage_name = f'coverage_{branch}.mha'
    coverage = slicer.util.loadVolume(str(run / coverage_name), {'show': False})
    coverage.SetName('Observed grayscale voxels')
    label_coverage = structures / labels['coverage']
    if label_coverage.name != coverage_name:
        node = slicer.util.loadVolume(str(label_coverage), {'show': False})
        node.SetName('Observed label voxels')
    seg = slicer.mrmlScene.AddNewNodeByClass('vtkMRMLSegmentationNode', 'Unverified candidates' if preview else 'Tissue masks')
    seg.CreateDefaultDisplayNodes()
    seg.SetReferenceImageGeometryParameterFromVolumeNode(gray)
    seg.GetDisplayNode().SetOpacity2DFill(0.08)
    seg.GetDisplayNode().SetOpacity2DOutline(1.0)
    ijk_to_ras = vtk.vtkMatrix4x4()
    gray.GetIJKToRASMatrix(ijk_to_ras)
    affine = slicer.util.arrayFromVTKMatrix(ijk_to_ras)
    half_voxel = np.abs(affine[:3, :3]).sum(axis=1) / 2
    measurements = {}
    focus = None
    for name, record in labels['structures'].items():
        if 'mask' not in record:
            continue
        mask = slicer.util.loadVolume(str(structures / record['mask']), {'show': False})
        label_name = name.capitalize() + ' candidate (unverified)' if preview else name
        sid = seg.GetSegmentation().AddEmptySegment(name, label_name, COLORS[name])
        slicer.util.updateSegmentBinaryLabelmapFromArray(slicer.util.arrayFromVolume(mask), seg, sid, mask)
        seg.GetDisplayNode().SetSegmentOpacity3D(sid, 0.28 if name == 'thyroid' else 1.0)
        slicer.mrmlScene.RemoveNode(mask)
        if 'stl' not in record:
            continue
        model = slicer.util.loadNodeFromFile(str(structures / record['stl']), 'ModelFile',
                                             {'coordinateSystem': slicer.vtkMRMLStorageNode.CoordinateSystemLPS})
        model.SetName(label_name + ' STL')
        display = model.GetDisplayNode()
        display.SetColor(*COLORS[name])
        display.SetOpacity(0.28 if name == 'thyroid' else 1.0)
        display.SetVisibility(False)
        # 整幅标签图带有背景，只有前景体素的外缘界定组织范围。
        voxels = slicer.util.arrayFromSegmentBinaryLabelmap(seg, sid, gray)
        indices = np.argwhere(voxels)[:, ::-1]
        ras = indices @ affine[:3, :3].T + affine[:3, 3]
        bounds = np.column_stack((ras.min(axis=0) - half_voxel, ras.max(axis=0) + half_voxel))
        center = ras.mean(axis=0).tolist()
        mesh_bounds = [0.0] * 6
        model.GetRASBounds(mesh_bounds)
        if focus is None or name == 'nodule':
            focus = center
        measurements[name] = dict(mask_center_ras_mm=center, mask_bounds_ras_mm=bounds.ravel().tolist(),
                                  stl_bounds_ras_mm=mesh_bounds)
    seg.CreateClosedSurfaceRepresentation()
    slicer.util.setSliceViewerLayers(background=gray, fit=True)
    if focus is not None:
        slicer.modules.markups.logic().JumpSlicesToLocation(*focus, True)
    view_node = manager.threeDWidget(0).threeDView().mrmlViewNode()
    view_node.SetBoxVisible(False)
    view_node.SetAxisLabelsVisible(False)
    slicer.util.resetThreeDViews()
    slicer.app.processEvents()
    render_views(manager, out / 'overlay.png')
    render_overview(manager, out / 'overview.png', measurements,
                    f"{manifest['kind']} | {len(measurements)} structures")
    if not slicer.util.saveScene(str(out / 'scene.mrb')):
        raise OSError('3D Slicer 未能写出场景')
    report = dict(slicer_version=slicer.app.applicationVersion, input_kind=manifest['kind'], branch=branch,
                  ijk_to_ras=affine.tolist(), spacing_mm=list(gray.GetSpacing()), structures=measurements,
                  stored_coordinates='numeric W as LPS mm; Slicer display RAS = (-Wx,-Wy,Wz)')
    if preview:
        report['stored_coordinates'] = 'local (X,Y,Z) as LPS mm; Slicer display RAS = (-X,-Y,Z)'
        report['status'] = manifest['status']
    (out / 'slicer_geometry.json').write_text(json.dumps(report, indent=2), encoding='utf-8')


def save_frame_review(transfer, out):
    out.mkdir(parents=True, exist_ok=False)
    scene = slicer.mrmlScene
    manager = slicer.app.layoutManager()
    manager.setLayout(slicer.vtkMRMLLayoutNode.SlicerLayoutOneUpRedSliceView)
    with np.load(transfer) as data:
        frames = data['frame_id']
        gray_frames, masks = data['gray'], data['mask']
        matrix = slicer.util.vtkMatrixFromArray(data['ijk_to_ras'])
        initial = int(data['initial_item'])
        threshold = float(data['threshold'])
        sources = [('Raw B-mode', 'vtkMRMLScalarVolumeNode', gray_frames),
                   (f'Unverified nodule candidate (threshold {threshold:g})', 'vtkMRMLLabelMapVolumeNode', masks)]
        sequences = []
        for name, volume_class, stack in sources:
            sequence = scene.AddNewNodeByClass('vtkMRMLSequenceNode', name)
            sequence.SetIndexName('Original frame')
            sequence.SetIndexUnit('')
            frame = scene.CreateNodeByClass(volume_class)
            frame.SetName(name)
            for index, pixels in zip(frames, stack):
                slicer.util.updateVolumeFromArray(frame, pixels[np.newaxis])
                frame.SetIJKToRASMatrix(matrix)
                sequence.SetDataNodeAtValue(frame, str(index))
            sequences.append(sequence)

        browser = scene.AddNewNodeByClass('vtkMRMLSequenceBrowserNode', f'TUM B-mode | sweep {int(data["sweep_id"])}')
        browser.SetAndObserveMasterSequenceNodeID(sequences[0].GetID())
        browser.AddSynchronizedSequenceNode(sequences[1])
        browser.SetIndexDisplayMode(browser.IndexDisplayAsIndexValue)
        browser.SetIndexDisplayFormat('%.0f')
        browser.SetSelectedItemNumber(initial)
        sequences[1].SetAttribute('PredictionSource', str(data['model_source']))
        sequences[1].SetAttribute('FirstValidRow', str(int(data['first_valid_row'])))

    gray, label = (browser.GetProxyNode(sequence) for sequence in sequences)
    label.CreateDefaultDisplayNodes()
    colors = scene.AddNewNodeByClass('vtkMRMLColorTableNode', 'Candidate outline color')
    colors.SetTypeToUser()
    colors.SetNumberOfColors(2)
    colors.SetColor(0, 'Background', 0, 0, 0, 0)
    colors.SetColor(1, 'Unverified nodule candidate', *COLORS['nodule'], 1)
    label.GetDisplayNode().SetAndObserveColorNodeID(colors.GetID())
    red_slice = manager.sliceWidget('Red').mrmlSliceNode()
    red_slice.SetUseLabelOutline(True)
    slicer.util.setSliceViewerLayers(background=gray, label=label, labelOpacity=1.0, fit=True)
    slicer.modules.sequences.toolBar().setActiveBrowserNode(browser)
    slicer.modules.sequences.setToolBarVisible(True)
    slicer.app.processEvents()
    if not slicer.util.saveScene(str(out / 'frame_review.mrb')):
        raise OSError('3D Slicer 未能写出逐帧查看场景')


def run(action, *args):
    try:
        window = slicer.util.mainWindow()
        window.setAttribute(qt.Qt.WA_DontShowOnScreen, True)
        window.resize(1200, 900)
        window.show()
        if action == 'scene':
            save_scene(*args)
        elif action == 'preview':
            out, transfer = map(Path, args)
            save_scene(out, out / 'candidates' / 'structures', 'A', out / 'slicer_3d')
            slicer.mrmlScene.Clear(0)
            save_frame_review(transfer, out / 'slicer_frames')
        else:
            raise ValueError(f'未知的 Slicer 操作 {action}')
    except Exception:
        traceback.print_exc()
        slicer.util.exit(1)
        return
    slicer.util.exit(0)
