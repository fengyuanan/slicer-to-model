"""Validate sourced calibration and independent cross-sweep landmarks without fitting."""

import argparse
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np

from core.io import digest, read_json, write_json
from .geometry import calibrated_poses
from .plus_handoff import frame_key


def missing_fields(calibration, independent, crossing):
    missing = []

    def require(record, keys, prefix):
        for key in keys:
            value = record.get(key)
            if value is None or (isinstance(value, str) and not value.strip()):
                missing.append(prefix+'.'+key)

    require(calibration, ('calibration_id', 'source', 'world_frame', 'pose_frame', 'units',
                         'pixel_coordinates', 'fit_observations', 'fit_records_source'), 'calibration')
    if calibration.get('pose_frame') == 'probe':
        if calibration.get('T_E_from_P') is not None:
            raise ValueError('位姿已对应探头，不能再次应用 T_E_from_P')
        if calibration.get('T_E_from_I') is None:
            require(calibration, ('T_P_from_I',), 'calibration')
    elif calibration.get('T_E_from_I') is None:
        if 'T_E_from_P' in calibration or 'T_P_from_I' in calibration:
            require(calibration, ('T_E_from_P', 'T_P_from_I'), 'calibration')
        else:
            missing.append('calibration.T_E_from_I')
    for i, fit in enumerate(calibration.get('fit_observations') or []):
        require(fit, ('observation_id', 'landmark_id', 'source_sha256', 'sweep_id', 'frame_id', 'pixel_uv'),
                f'calibration.fit_observations[{i}]')
        if any(x is None for x in fit.get('pixel_uv') or []):
            missing.append(f'calibration.fit_observations[{i}].pixel_uv')
    if not calibration.get('bindings'):
        missing.append('calibration.bindings')
    for i, binding in enumerate(calibration.get('bindings', [])):
        require(binding, ('source_sha256', 'sweep_id', 'tracking_reference_id', 'mounting_id', 'source',
                          'T_W_from_tracking_reference'), f'calibration.bindings[{i}]')
    for label, document, field in (('independent', independent, 'points'), ('cross_sweep', crossing, 'pairs')):
        require(document, ('source', 'world_frame', 'calibration_id', 'units', 'pixel_coordinates'), label)
        if not document.get(field):
            missing.append(label+'.'+field)
        for i, row in enumerate(document.get(field, [])):
            prefix = f'{label}.{field}[{i}]'
            if field == 'points':
                observations = [(prefix, row)]
                require(row, ('world_xyz_mm', 'reference_source', 'reference_acquisition_id'), prefix)
                if any(x is None for x in row.get('world_xyz_mm') or []):
                    missing.append(prefix+'.world_xyz_mm')
            else:
                require(row, ('landmark_id', 'role'), prefix)
                observations = [(prefix+'.'+side, row.get(side, {})) for side in ('a', 'b')]
            for location, observation in observations:
                require(observation, ('observation_id', 'landmark_id', 'role', 'source_sha256', 'sweep_id',
                                      'frame_id', 'timestamp_s', 'pixel_uv'), location)
                if any(x is None for x in observation.get('pixel_uv') or []):
                    missing.append(location+'.pixel_uv')
    return sorted(set(missing))


def error_summary(rows):
    if not rows:
        return dict(point_count=0, rms_error_mm=None, max_error_mm=None, points=[])
    errors = np.asarray([r['error_mm'] for r in rows])
    return dict(point_count=len(rows), rms_error_mm=float(np.sqrt(np.mean(errors**2))),
                max_error_mm=float(errors.max()), points=rows)


def observation_signature(row):
    uv = np.asarray(row['pixel_uv'], dtype=float)
    if uv.shape != (2,) or not np.isfinite(uv).all():
        raise ValueError('像素须有两个有限坐标')
    if any(type(row[key]) is not int for key in ('frame_id', 'sweep_id')):
        raise ValueError('扫查号和帧号必须为整数')
    return (*frame_key(row), *uv)


def pair_summaries(selection, rows):
    groups = {}
    names = [s['file'] for s in selection['inputs']]
    for transverse in (name for name in names if name.startswith('transverse_')):
        for longitudinal in (name for name in names if name.startswith('longitudinal_')):
            groups[(transverse, longitudinal)] = []
    for row in rows:
        groups[(row['transverse'], row['longitudinal'])].append(row)
    result = []
    for (transverse, longitudinal), group in groups.items():
        summary = error_summary(group)
        del summary['points']
        result.append(dict(transverse=transverse, longitudinal=longitudinal, **summary))
    return result


def image_chain(calibration):
    """将成像平面变换统一到实际跟踪刚体；公共参考变换单独左乘。"""
    chain = dict(calibration)
    chain.pop('bindings')
    if chain.get('T_E_from_I') is None:
        chain.pop('T_E_from_I', None)
        if chain['pose_frame'] == 'probe':
            chain.pop('T_E_from_P', None)
            chain['T_E_from_I'] = chain.pop('T_P_from_I')
    return chain


def evaluate_calibration(selection, poses, calibration, independent=None, crossing=None, *, tolerance_mm=None):
    if tolerance_mm is not None and (not np.isfinite(tolerance_mm) or tolerance_mm <= 0):
        raise ValueError('容差必须是有限正毫米值')
    if calibration.get('fit_observations') is not None and not isinstance(calibration['fit_observations'], list):
        raise ValueError('fit_observations 必须提供拟合观测清单，未知不能记为空清单')
    missing = missing_fields(calibration, independent or {}, crossing or {})
    # 一项缺资料时保留另一项完整的分母，不丢弃未填完的行来制造可测结果。
    incomplete = {item.split('.')[0] for item in missing}
    if 'independent' in incomplete:
        independent = None
    if 'cross_sweep' in incomplete:
        crossing = None
    first = 'transverse_scan_1.hdf5'
    has_first = any(s['file'] == first and s['sweep_id'] == 2 for s in selection['inputs'])
    if 'calibration' in incomplete or (independent is None and crossing is None):
        report = dict(status='blocked_missing_information', missing_fields=missing, units='mm',
                      acceptance='not_assessed_incomplete_evidence', independent=error_summary([]),
                      cross_sweep=error_summary([]), by_sweep_pair=pair_summaries(selection, []))
        if has_first:
            report['first_sweep_independent'] = error_summary([])
        return report
    if calibration['pose_frame'] not in ('end_effector', 'probe'):
        raise ValueError('pose_frame 必须明确为 end_effector 或 probe，并由 source 说明已有变换')
    for document in (calibration, independent, crossing):
        if document is None:
            continue
        if document['units'] != 'mm' or document['pixel_coordinates'] != 'original_zero_based_uv':
            raise ValueError('空间坐标必须为 mm，像素必须为原图零基 u,v')
        if document['world_frame'] != calibration['world_frame'] or document.get('calibration_id') != calibration['calibration_id']:
            raise ValueError('参考点的共同世界系或 calibration_id 不符')
    sources = {(r['source_sha256'], r['sweep_id']): r for r in selection['inputs']}
    bindings = {(r['source_sha256'], r['sweep_id']): r for r in calibration['bindings']}
    if len(bindings) != len(calibration['bindings']) or not bindings.keys() <= sources.keys():
        raise ValueError('标定适用来源与冻结输入不符或重复')
    source_keys = [str(s) for s in poses['source_sha256']]
    keys = list(zip(source_keys, map(int, poses['sweep_id']), map(int, poses['frame_id'])))
    if len(set(keys)) != len(keys) or set(keys) != {frame_key(r) for r in selection['frames']}:
        raise ValueError('位姿缓存与冻结清单的联合来源不符')
    lookup = {key: i for i, key in enumerate(keys)}
    rows = {frame_key(row): row for row in selection['frames']}
    if len({b['mounting_id'] for b in bindings.values()}) != 1:
        raise ValueError('不同安装记录不能共用同一份固定外参')
    aligned, references = {}, {}
    for key, binding in bindings.items():
        if binding.get('file', sources[key]['file']) != sources[key]['file']:
            raise ValueError('标定文件名与来源不符')
        world_from_tracking = calibrated_poses(np.eye(4)[None],
            dict(source=binding['source'], T_E_from_I=binding['T_W_from_tracking_reference']))[0]
        reference = references.setdefault(binding['tracking_reference_id'], world_from_tracking)
        if not np.allclose(world_from_tracking, reference, rtol=0, atol=1e-9):
            raise ValueError('同一跟踪参考系到共同世界系的变换不一致')
        aligned[key] = world_from_tracking
    fit_ids = {row['observation_id'] for row in calibration['fit_observations']}
    fit_signatures = {observation_signature(row) for row in calibration['fit_observations']}
    fit_landmarks = {row['landmark_id'] for row in calibration['fit_observations']}
    for fit in calibration['fit_observations']:
        row = rows.get(frame_key(fit))
        if row is not None and row.get('split', 'candidate') != 'candidate':
            raise ValueError('留出和排除帧不可参与拟合')
    chain = image_chain(calibration)
    observed_ids, observed_signatures = set(), set()

    def project(observation):
        key = frame_key(observation)
        signature = observation_signature(observation)
        if (observation['role'] != 'validation' or observation['observation_id'] in fit_ids
                or signature in fit_signatures or observation['landmark_id'] in fit_landmarks):
            raise ValueError('拟合与验证观测混用')
        if observation['observation_id'] in observed_ids or signature in observed_signatures:
            raise ValueError('验证观测重复，不能重复计入评价分母')
        observed_ids.add(observation['observation_id'])
        observed_signatures.add(signature)
        if key not in lookup:
            raise ValueError(f'观测来源未匹配冻结清单：{key}')
        if key[:2] not in bindings:
            raise ValueError('观测帧缺少对应来源的标定绑定')
        i = lookup[key]
        if (rows[key]['exclusion_reason'] is not None or not poses['valid_pose'][i]
                or not np.isfinite(poses['T_unverified_from_E'][i]).all()):
            raise ValueError('观测帧没有有效同步位姿')
        if (not np.isfinite(observation['timestamp_s'])
                or not np.isclose(observation['timestamp_s'], poses['frame_time_s'][i], atol=5.1e-13, rtol=0)
                or not np.isclose(poses['frame_time_s'][i], rows[key]['timestamp_s'], atol=5.1e-13, rtol=0)):
            raise ValueError('观测时间戳与原帧不符，不能跨文件套用时钟')
        source = sources[key[:2]]
        uv = signature[-2:]
        height, width = source['shape_yx']
        if not (0 <= uv[0] < width and source['first_valid_row'] <= uv[1] < height):
            raise ValueError('像素须位于原图的有效成像区，裁剪后行号应先加回 first_valid_row')
        pose_from_image = calibrated_poses(poses['T_unverified_from_E'][i:i+1], chain)[0]
        point = aligned[key[:2]] @ pose_from_image @ np.asarray(source['T_I_from_original_pixel']) @ [*uv, 0, 1]
        return point[:3], source

    independent_rows = []
    for observation in independent['points'] if independent else ():
        actual = np.asarray(observation['world_xyz_mm'], dtype=float)
        if actual.shape != (3,) or not np.isfinite(actual).all():
            raise ValueError('独立空间点须有三个有限毫米坐标')
        predicted, source = project(observation)
        independent_rows.append(dict(observation_id=observation['observation_id'], landmark_id=observation['landmark_id'],
            source_sha256=observation['source_sha256'], sweep_id=observation['sweep_id'], frame_id=observation['frame_id'],
            file=source['file'], timestamp_s=observation['timestamp_s'], reference_source=observation['reference_source'],
            reference_acquisition_id=observation['reference_acquisition_id'], pixel_uv=observation['pixel_uv'], predicted_world_xyz_mm=predicted.tolist(),
            reference_world_xyz_mm=actual.tolist(), residual_xyz_mm=(predicted-actual).tolist(),
            error_mm=float(np.linalg.norm(predicted-actual))))
    # 两项指标分开计分，允许同一观测同时有独立坐标和横纵对应依据。
    observed_ids.clear()
    observed_signatures.clear()
    cross_rows = []
    for pair in crossing['pairs'] if crossing else ():
        if (pair['role'] != 'validation' or pair['a']['landmark_id'] != pair['landmark_id']
                or pair['b']['landmark_id'] != pair['landmark_id']):
            raise ValueError('横纵点对须为同一已确认标志点的独立验证观测')
        a, source_a = project(pair['a'])
        b, source_b = project(pair['b'])
        filenames = (source_a['file'], source_b['file'])
        if filenames[0].startswith('longitudinal_'):
            filenames = filenames[::-1]
        if not (filenames[0].startswith('transverse_') and filenames[1].startswith('longitudinal_')):
            raise ValueError('横纵校验需要一份横扫和一份纵扫来源')
        cross_rows.append(dict(landmark_id=pair['landmark_id'], a=pair['a'], b=pair['b'],
            transverse=filenames[0], longitudinal=filenames[1],
            a_world_xyz_mm=a.tolist(), b_world_xyz_mm=b.tolist(), residual_xyz_mm=(a-b).tolist(),
            error_mm=float(np.linalg.norm(a-b))))
    report = dict(status='measured', input_kind=selection.get('kind', 'source-bound frozen frame selection'),
        calibration_id=calibration['calibration_id'], world_frame=calibration['world_frame'],
        coordinate_chain='T_W_from_tracking_reference @ T_tracking_reference_from_pose(t) @ T_pose_from_I @ T_I_from_original_pixel',
        units='mm', independent=error_summary(independent_rows), cross_sweep=error_summary(cross_rows),
        acceptance='not_assessed_no_tolerance',
        independence='observation IDs, landmark IDs and source-frame-pixel signatures checked against fitting records',
        independent_source_counts=dict(Counter(r['file'] for r in independent_rows)),
        by_sweep_pair=pair_summaries(selection, cross_rows), missing_fields=missing)
    # 部分测量仍可供定位错位，但未覆盖的扫查不能分享已测点的容差结论。
    unpaired = {s['file'] for s in sources.values()} - {r[k] for r in cross_rows for k in ('transverse', 'longitudinal')}
    report['sweeps_without_pairs'] = sorted(unpaired)
    if has_first:
        first_rows = [r for r in independent_rows if r['file'] == first]
        report['first_sweep_independent'] = error_summary(first_rows)
        if not first_rows:
            missing.append('independent.transverse_scan_1.sweep_2')
    if missing or unpaired:
        report.update(status='partially_measured', acceptance='not_assessed_incomplete_evidence')
    if tolerance_mm is not None:
        report['tolerance_mm'] = tolerance_mm
        for metric in ('independent', 'cross_sweep'):
            maximum = report[metric]['max_error_mm']
            report[metric]['within_tolerance'] = None if maximum is None else maximum <= tolerance_mm
        if report['status'] == 'measured':
            within = all(report[m]['within_tolerance'] for m in ('independent', 'cross_sweep'))
            report['acceptance'] = 'within_supplied_tolerance' if within else 'outside_supplied_tolerance'
    return report


def checked_sweep(sweep, file_sha256, selection_path, calibration_path, check_path):
    """将已验收的来源绑定应用于单段，禁止套用其他批次的标定结果。"""
    report = read_json(check_path)
    if report.get('status') != 'measured' or report.get('acceptance') != 'within_supplied_tolerance':
        raise ValueError('独立点和横纵扫尚未同时通过约定容差')
    files = report['input_files']
    paths = {k: Path(files[k]['path']) for k in ('input_audit', 'pose_cache', 'independent', 'cross_sweep')}
    paths['calibration'] = calibration_path
    for name, path in paths.items():
        if digest(path) != files[name]['sha256']:
            raise ValueError(f'标定核验后文件已变化：{name}')
    audit = read_json(paths['input_audit'])
    if (audit['status'] != 'passed' or digest(selection_path) != audit['selection_checksums'][audit['selection']]
            or audit['pose_cache_sha256'] != files['pose_cache']['sha256']):
        raise ValueError('冻结清单或位姿缓存与标定核验不一致')

    calibration = read_json(calibration_path)
    plan = read_json(selection_path)
    identity = (sweep.metadata.get('source_sha256') or file_sha256, sweep.sweep_id)
    sources = {(r['source_sha256'], r['sweep_id']): r for r in plan['inputs']}
    if identity not in sources:
        raise ValueError('本次输入没有匹配的标定来源')
    source = sources[identity]
    if (tuple(source['shape_yx']) != sweep.geometry.shape or source['first_valid_row'] != sweep.geometry.first_row
            or not np.allclose(source['T_I_from_original_pixel'], sweep.geometry.image_from_pixel, rtol=0, atol=1e-12)):
        raise ValueError('原图像素几何与标定来源不符')

    # 从受检观测复算，有效位姿与原始帧号必须和将送入 PLUS 的帧逐一对应。
    with np.load(paths['pose_cache']) as cache:
        measured = evaluate_calibration(plan, cache, calibration, read_json(paths['independent']),
                                        read_json(paths['cross_sweep']), tolerance_mm=report['tolerance_mm'])
        if measured['acceptance'] != 'within_supplied_tolerance':
            raise ValueError('复算标定误差未通过约定容差')
        match = (cache['source_sha256'] == identity[0]) & (cache['sweep_id'] == identity[1])
        lookup = {fid: i for i, fid in enumerate(cache['frame_id']) if match[i]}
        ix = [lookup[fid] for fid in sweep.ids]
        if (not np.array_equal(cache['valid_pose'][ix], sweep.reasons == 'ok')
                or not np.allclose(cache['frame_time_s'][ix], sweep.times, rtol=0, atol=1e-12, equal_nan=True)
                or not np.allclose(cache['T_unverified_from_E'][ix], sweep.end_poses, rtol=0, atol=1e-9, equal_nan=True)):
            raise ValueError('时间或位姿与标定核验不一致')

    binding = next(r for r in calibration['bindings'] if (r['source_sha256'], r['sweep_id']) == identity)
    world = np.asarray(binding['T_W_from_tracking_reference'], dtype=float)
    chain = image_chain(calibration)
    chain['binding'] = binding
    verification = dict(report_sha256=digest(check_path), calibration_sha256=files['calibration']['sha256'],
                        tolerance_mm=measured['tolerance_mm'])
    for key in ('independent', 'cross_sweep'):
        verification[key] = {k: measured[key][k] for k in ('point_count', 'rms_error_mm', 'max_error_mm')}
    chain['verification'] = verification
    return replace(sweep, end_poses=world @ sweep.end_poses), chain


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, required=True, help='plus_calibration_inspect output / inputs')
    parser.add_argument('--calibration', type=Path, required=True)
    parser.add_argument('--independent', type=Path)
    parser.add_argument('--cross-sweep', type=Path)
    parser.add_argument('--tolerance-mm', type=float)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    if Path(__file__).resolve().parents[1]/'outputs' not in out.parents:
        parser.error('--out 必须位于本工作树 outputs/ 下')
    out.mkdir(parents=True)
    try:
        audit = read_json(args.inputs/'manifest.json')
        if audit['status'] != 'passed' or digest(Path(audit['selection'])) != audit['selection_checksums'][audit['selection']]:
            raise ValueError('输入核查未通过或冻结清单已变化')
        if digest(args.inputs/'source_poses_unverified.npz') != audit.get('pose_cache_sha256'):
            raise ValueError('位姿缓存哈希缺失或已变化，请重跑本轮输入检查')
        with np.load(args.inputs/'source_poses_unverified.npz') as poses:
            report = evaluate_calibration(read_json(Path(audit['selection'])), poses,
                read_json(args.calibration), read_json(args.independent) if args.independent else None,
                read_json(args.cross_sweep) if args.cross_sweep else None, tolerance_mm=args.tolerance_mm)
    except (OSError, ValueError, KeyError, TypeError) as err:
        report = dict(status='rejected', error=str(err))
    files = dict(input_audit=args.inputs/'manifest.json', pose_cache=args.inputs/'source_poses_unverified.npz',
                 calibration=args.calibration, independent=args.independent, cross_sweep=args.cross_sweep)
    report['input_files'] = {name: dict(path=str(path.resolve()), sha256=digest(path) if path.is_file() else None)
                             for name, path in files.items() if path is not None}
    write_json(out/'calibration_check.json', report)
    print(f'{out} | {report["status"]} | {report.get("acceptance", "NA")}')
    if report['status'] != 'measured' or report.get('acceptance') == 'outside_supplied_tolerance':
        raise SystemExit(2)


if __name__ == '__main__':
    main()
