"""在独立目录执行 PLUS 的 vtkFreehandCalibration3NWiresfCal20Test。"""

import argparse
import hashlib
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from urllib.request import urlopen
from xml.etree import ElementTree as ET

from core.io import digest, write_json


DATA_COMMIT = '1c3e1bbd0ce068f6cc1d4d9081819712e042101a'
DATA_URL = f'https://raw.githubusercontent.com/PlusToolkit/PlusLibData/{DATA_COMMIT}/'
# 与 PlusCalibration/Testing/CMakeLists.txt 中的四个入参逐一对应。
INPUTS = {
    'config-file': ('ConfigFiles/PlusDeviceSet_fCal_Sim_SpatialCalibration_2.0.xml',
                    '1b0bd9de8a804f4925946d99ad9ed061e454a104017df0ca6370319f0541199d'),
    'calibration-seq-file': ('TestImages/fCal_Test_Calibration_3NWires_fCal2.0.igs.mha',
                             'df5da2c98d7bb32a654b36c9dd1bcb1570a4a9fa14f4756052b6e60647450512'),
    'validation-seq-file': ('TestImages/fCal_Test_Validation_3NWires_fCal2.0.igs.mha',
                            'c0c14fdd436431feddcd6182d5cba5f170e07d143a1d4fdda1a09cf25b5a15c4'),
    'baseline-file': ('TestImages/FreehandCalibration3NWires_fCal2.0.results.xml',
                      '97fd2accfc4dfbcaea8f5f56f92d0c2bd42f2464b7f1934f0134b5981fc11ab2'),
}


def prepare_inputs(data):
    paths = {}
    for option, (name, expected) in INPUTS.items():
        path = data / name
        if path.exists():
            if digest(path) != expected:
                raise ValueError(f'本地文件与 PLUS 固定版本不符，已保留原文件 {path}')
        else:
            with urlopen(DATA_URL + name, timeout=60) as response:
                content = response.read()
            if hashlib.sha256(content).hexdigest() != expected:
                raise ValueError(f'下载的文件校验失败 {name}')
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open('xb') as stream:
                stream.write(content)
        paths[option] = path
    return paths


def summarize_frames(frames):
    failed = []
    errors = {}
    for index, frame in enumerate(frames):
        if int(frame.attrib['Index']) != index:
            raise ValueError('帧编号缺失或重复')
        if frame.attrib['SegmentationStatus'] != 'OK':
            failed.append(index)
            continue
        points = frame.findall('ReprojectionError3DList/ReprojectionError3D')
        if len(points) != 3 or len({p.attrib['WireName'] for p in points}) != 3:
            raise ValueError(f'第 {index} 帧的三组 N 线重投影数据不完整')
        for point in points:
            value = float(point.attrib['ErrorMm'])
            if not math.isfinite(value) or value < 0:
                raise ValueError(f'第 {index} 帧含无效三维误差')
            errors[index, point.attrib['WireName']] = value
    if not errors:
        raise ValueError('没有有效的三维重投影点')

    # igsioMath::ComputePercentile 在各序列内按点排序，先取整再截尾。
    values = sorted(errors.values())
    kept = values[:math.floor(0.95 * len(values) + 0.5)]
    worst_frame, worst_wire = max(errors, key=errors.get)
    summary = dict(
        frames=len(frames), valid_frames=len(frames) - len(failed), failed_frames=failed,
        lowest_95_percent=dict(points=len(kept), mean_mm=statistics.fmean(kept),
                               stddev_mm=statistics.pstdev(kept)),
        all_points=dict(points=len(values), mean_mm=statistics.fmean(values),
                        rms_mm=math.sqrt(statistics.fmean(x*x for x in values)),
                        max_mm=values[-1], max_frame=worst_frame, max_wire=worst_wire))
    return summary, errors


def read_result(path):
    root = ET.parse(path)
    transform = root.find("CalibrationResults/Transform[@From='Image'][@To='Probe']")
    if transform is None:
        raise ValueError(f'缺少 ImageToProbe 矩阵 {path}')
    numbers = [float(x) for x in transform.attrib['Matrix'].split()]
    if len(numbers) != 16 or not all(map(math.isfinite, numbers)):
        raise ValueError(f'无效的 ImageToProbe 矩阵 {path}')
    result = dict(xml=str(path), sha256=digest(path), ImageToProbe=[numbers[i:i+4] for i in range(0, 16, 4)])
    stats = root.find('ErrorReport/ReprojectionError3DStatistics')
    points = {}
    for group in ('Calibration', 'Validation'):
        frames = root.findall(f'ErrorReport/{group}Data/Frame')
        key = group.lower()
        summary, points[key] = summarize_frames(frames)
        official = dict(mean_mm=float(stats.attrib[group + 'MeanMm']),
                        stddev_mm=float(stats.attrib[group + 'StdDevMm']))
        # XML 中汇总和逐点值都经过十进制舍入。
        summary['official_xml'] = official
        summary['matches_xml'] = all(math.isclose(value, summary['lowest_95_percent'][name],
                                                    abs_tol=1e-6) for name, value in official.items())
        result[key] = summary
    return result, points


def compare_results(actual_xml, baseline_xml):
    actual, measured = read_result(actual_xml)
    baseline, expected = read_result(baseline_xml)
    comparison = dict(matrix_max_abs_difference=max(
        abs(x-y) for a, b in zip(actual['ImageToProbe'], baseline['ImageToProbe']) for x, y in zip(a, b)))
    for key in ('calibration', 'validation'):
        current, reference = measured[key], expected[key]
        same = current.keys() == reference.keys() and actual[key]['frames'] == baseline[key]['frames']
        comparison[key] = dict(same_frame_wire_ids=same, max_abs_difference_mm=(
            max(abs(current[k] - reference[k]) for k in current) if same else None))
    return dict(actual=actual, baseline=baseline, comparison=comparison)


def run(data, out, probe):
    inputs = prepare_inputs(data)
    run_dir = out / datetime.now().strftime('run-%Y%m%d-%H%M%S-%f')
    run_dir.mkdir(parents=True)
    # PLUS 按 exe 所在目录读取 PlusConfig.xml。隔离本次日志和 XML，只给子进程补 DLL 路径。
    exe = run_dir / probe.name
    shutil.copy2(probe, exe)
    config = ET.Element('PlusConfig', LogLevel='3', OutputDirectory='.', DeviceSetConfigurationDirectory='.',
                        ImageDirectory='.', ModelDirectory='.', ScriptsDirectory='.',
                        EditorApplicationExecutable='notepad.exe')
    ET.ElementTree(config).write(run_dir / 'PlusConfig.xml', encoding='utf-8')
    env = os.environ.copy()
    env['PATH'] = str(probe.parent) + os.pathsep + env['PATH']
    args = [str(exe)] + [f'--{key}={path}' for key, path in inputs.items()]
    command = dict(test='vtkFreehandCalibration3NWiresfCal20Test', cwd=str(run_dir),
                   argv=args, path_prepend=str(probe.parent), probe_sha256=digest(exe),
                   data_url=DATA_URL, inputs_sha256={name: sha for name, sha in INPUTS.values()},
                   replay=[sys.executable, '-B', '-m', 'ultrasound.plus_fcal', '--probe', str(probe),
                           '--data', str(data), '--out', str(out)])
    write_json(run_dir / 'command.json', command)
    log = run_dir / 'ProbeCalibration.log'
    with log.open('wb') as stream:
        process = subprocess.run(args, cwd=run_dir, env=env, stdout=stream, stderr=subprocess.STDOUT)
    output = log.read_text(encoding='utf-8', errors='replace')
    files = list(run_dir.glob('*.Calibration.results.xml'))
    if len(files) != 1:
        raise RuntimeError(f'PLUS 未生成唯一结果 XML，退出码 {process.returncode}，详见 {log}')

    report = compare_results(files[0], inputs['baseline-file'])
    actual = report['actual']
    matrix = '\n'.join(' '.join(str(v) for v in row) for row in actual['ImageToProbe'])
    (run_dir / 'ImageToProbe.txt').write_text(matrix + '\n', encoding='ascii')
    compared = 'Compare with baseline:' in output
    errors = sorted(set(re.findall('ERROR|WARNING', output)))
    report['returncode'] = process.returncode
    report['baseline_passed'] = compared and process.returncode == 0
    report['ctest_log_matches'] = errors
    report['ctest_passed'] = report['baseline_passed'] and not errors
    groups = ('calibration', 'validation')
    for key in groups:
        counts = re.search(rf'Segmentation success rate of {key} images: (\d+) out of (\d+)', output)
        actual[key]['matches_log'] = bool(counts and tuple(map(int, counts.groups())) ==
                                          (actual[key]['valid_frames'], actual[key]['frames']))
    report['verified'] = report['ctest_passed'] and all(
        actual[k]['matches_log'] and actual[k]['matches_xml'] and report['baseline'][k]['matches_xml']
        and report['comparison'][k]['same_frame_wire_ids'] for k in groups)
    write_json(run_dir / 'summary.json', report)
    if not report['verified']:
        raise RuntimeError(f'标定或复核未通过，详见 {run_dir}')
    return run_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', required=True, type=Path, help='fCal 2.0 数据目录，缺失文件按固定版本下载')
    parser.add_argument('--out', required=True, type=Path, help='每次运行在此创建独立目录')
    parser.add_argument('--probe', type=Path, help='官方 ProbeCalibration.exe 路径')
    args = parser.parse_args()
    probe = args.probe or args.out / 'runtime/bin/ProbeCalibration.exe'
    print(run(args.data.resolve(), args.out.resolve(), probe.resolve(strict=True)) / 'summary.json')


if __name__ == '__main__':
    main()
