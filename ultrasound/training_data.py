"""离线盘点指定实拍选帧及已知几何合成数据，核查留出隔离，输出训练准备清单。"""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import h5py
import numpy as np

from core.io import write_json
from . import openhrf
from .openhrf import IMAGE, read_sweep
from .optimization import file_record, load_plus_run, read_sequence_header


IDENTITY_FIELDS = ['source_sha256', 'sweep_id', 'frame_id']


def frame_key(row):
    return tuple(row[key] for key in IDENTITY_FIELDS)


def read_sequence_pixels(path):
    """读取本轮 B 导出的 LOCAL、未压缩、小端 float32 合成序列。"""
    header = read_sequence_header(path)
    if (header['ElementDataFile'] != 'LOCAL' or header['ElementType'] != 'MET_FLOAT'
            or header['CompressedData'] != 'False' or header['BinaryDataByteOrderMSB'] != 'False'):
        raise ValueError('合成像素核查要求 B 的 LOCAL 未压缩小端 float32 序列')
    size = np.fromstring(header['DimSize'], dtype=int, sep=' ')
    with path.open('rb') as stream:
        for line in stream:
            if line.strip() == b'ElementDataFile = LOCAL':
                break
        pixels = np.fromfile(stream, dtype='<f4')
    if len(size) != 3 or np.any(size <= 0) or pixels.size != int(np.prod(size)) or not np.isfinite(pixels).all():
        raise ValueError('合成序列像素尺寸或数值不符合 MHA 头')
    return header, pixels.reshape(tuple(size[::-1]))


def audit_real_selection(manifest_path, data_root):
    """按原文件帧号重读四段的轻量元数据及位姿同步，不读取 B-mode 像素或 RF。"""
    manifest = json.loads(Path(manifest_path).read_text(encoding='utf-8'))
    rows = manifest['frames']
    keys = [frame_key(row) for row in rows]
    if manifest['stage'] != 'frame_selection' or len(set(keys)) != len(keys):
        raise ValueError('实拍选帧阶段或联合帧标识重复')
    if any(row['split'] not in ('candidate', 'holdout', 'excluded') for row in rows):
        raise ValueError('实拍存在未知划分')
    counts = Counter(row['split'] for row in rows)
    if (manifest['total'] != len(rows) or manifest['candidates'] != counts['candidate']
            or manifest['holdout'] != counts['holdout']
            or manifest['valid_pose'] != counts['candidate'] + counts['holdout']
            or manifest['fused_frames'] != 0
            or [row['candidate_order'] for row in rows if row['split'] == 'candidate'] != list(range(counts['candidate']))):
        raise ValueError('实拍划分计数、候选顺序或未融合状态不一致')
    sources, sweeps, subject_ids, matched_keys = [], [], set(), []
    for source, summary in zip(manifest['inputs'], manifest['sweeps'], strict=True):
        path = (Path(data_root) / source['file']).resolve()
        source_key = (source['source_sha256'], source['sweep_id'])
        block = [row for row in rows if frame_key(row)[:2] == source_key]
        if (not block or (summary['source_sha256'], summary['sweep_id']) != source_key
                or any(row['file'] != source['file'] for row in block)):
            raise ValueError('实拍源扫查与帧索引不一致')
        stat = path.stat()
        with h5py.File(path, 'r') as file:
            sweep = read_sweep(file, source['sweep_id'], 0, None, source['max_pose_gap_s'])
            names = []
            file.visit(names.append)
            metadata = {key: file['metadata/'+key].asstr()[()] for key in ('subject/id', 'subject/type', 'credit')}
            evidence_paths = {kind: [name for name in names if any(token in name.lower() for token in tokens)]
                              for kind, tokens in dict(calibration=('calibr', 'extrinsic', 't_e_from'),
                                                       labels=('segmentation', 'mask', 'label'),
                                                       license=('license', 'licence')).items()}
            sources.append(dict(path=str(path), bytes=stat.st_size, mtime_ns=stat.st_mtime_ns,
                                source_sha256=source['source_sha256'], source_hash_status='declared_by_main_not_rehashed',
                                subject=metadata, description=str(file.attrs.get('description', '')),
                                bmode_shape=list(file[IMAGE+'values'].shape), pose_samples=sweep.metadata['pose_samples'],
                                declared_license=sweep.metadata['license'],
                                evidence_paths=evidence_paths, root_attributes={key: str(value) for key, value in file.attrs.items()}))
        subject_ids.add(metadata['subject/id'])
        if metadata['subject/type'] != 'phantom' or not metadata['subject/id']:
            raise ValueError('当前实拍盘点要求有来源标识的仿体')
        if not np.array_equal(sweep.ids, [row['frame_id'] for row in block]):
            raise ValueError('实拍原文件帧号与选定扫查不一致')
        for i, row in enumerate(block):
            if not np.isclose(row['timestamp_s'], sweep.times[i], rtol=0, atol=1e-12):
                raise ValueError('实拍原始帧时间与清单不一致')
            valid = sweep.reasons[i] == 'ok'
            if ((row['split'] != 'excluded') != valid
                    or (valid and row['exclusion_reason'] is not None)
                    or (not valid and row['exclusion_reason'] != str(sweep.reasons[i]))
                    or (row['split'] != 'candidate' and row['candidate_order'] is not None)):
                raise ValueError('实拍位姿有效性、排除原因或划分不一致')
        heldout = [row['frame_id'] for row in block if row['split'] == 'holdout']
        candidate_count = sum(row['split'] == 'candidate' for row in block)
        if (heldout != [summary['holdout_frame_id']] or summary['total'] != len(block)
                or summary['valid_pose'] != int(np.count_nonzero(sweep.reasons == 'ok'))
                or summary['candidates'] != candidate_count):
            raise ValueError('实拍逐扫查留出记录与汇总不一致')
        sweeps.append(dict(source_sha256=source_key[0], sweep_id=source_key[1], file=source['file'],
                           frame_id_range=[int(sweep.ids[0]), int(sweep.ids[-1])],
                           total=len(block), candidates=candidate_count, holdout_frame_ids=heldout))
        matched_keys.extend(frame_key(row) for row in block)
    if (len(subject_ids) != 1 or Counter(matched_keys) != Counter(keys)
            or dict(Counter(row['exclusion_reason'] for row in rows if row['split'] == 'excluded')) != manifest['excluded_by_reason']):
        raise ValueError('实拍对象、源覆盖或排除计数不一致')
    object_id = 'Open-H-RF/TUM/' + next(iter(subject_ids))
    index = {split: [dict(row, object_id=object_id) for row in rows if row['split'] == split]
             for split in ('candidate', 'holdout', 'excluded')}
    input_keys = {frame_key(row) for row in index['candidate']}
    holdout_keys = {frame_key(row) for row in index['holdout']}
    if input_keys & holdout_keys:
        raise ValueError('实拍候选与留出联合标识泄漏')
    evidence = dict(object_id=object_id, object_count=1, source_sweep_count=len(sweeps), sources=sources, sweeps=sweeps,
                    dataset=openhrf.DATASET, adapter_pinned_revision=openhrf.REVISION,
                    counts=dict(total=len(rows), valid_pose=manifest['valid_pose'], candidates=counts['candidate'],
                                engineering_holdout=counts['holdout'], excluded=counts['excluded'], fused_frames=0),
                    coordinates=manifest['coordinates'], holdout_policy=manifest['holdout_policy'],
                    holdout_role='within_object_engineering_check', independent_test_objects=0,
                    candidate_holdout_overlap=0, actual_sequence_audit='not_available_no_real_PLUS_sequence',
                    calibration=dict(status='unverified', coordinates=manifest['coordinates'],
                                     evidence_scope='selected HDF5 paths and main selection manifest'),
                    aligned_dense_reference=dict(status='unknown', reason='指定清单未提供对齐密集灰度参考'),
                    reference_labels=dict(status='not_found_in_inspected_HDF5' if not any(s['evidence_paths']['labels'] for s in sources)
                                          else 'requires_review', independent_3d_reference='unknown'),
                    license=dict(status='unknown', adapter_declarations=sorted({s['declared_license'] for s in sources}),
                                 primary_evidence_paths=[p for s in sources for p in s['evidence_paths']['license']],
                                 reason='适配器许可声明已记录，离线未独立核验原始许可条款'))
    return evidence, index


def audit_synthetic_holdout(manifest_path):
    """逐帧核对已知合成多段的联合标识、选择掩码、MHA 序列与父帧留出。"""
    run = load_plus_run(manifest_path)
    provenance = run.provenance
    family_id = provenance['reference_provenance']['source']['synthetic_source']
    parent_by_key = {}
    for source, part in zip(provenance['source_segments'], provenance['source_partitions'], strict=True):
        for local_id, parent_id in zip(part['local_frame_ids'], part['parent_frame_ids'], strict=True):
            parent_by_key[(source['source_sha256'], source['sweep_id'], local_id)] = parent_id
    header, sequence_pixels = read_sequence_pixels(run.files['sequence'])
    sequence_keys = [(header[f'Seq_Frame{i:04d}_SourceSha256'], int(header[f'Seq_Frame{i:04d}_SourceSweepId']),
                      int(header[f'Seq_Frame{i:04d}_SourceFrameId'])) for i in range(run.manifest['plus']['sequence_frames'])]
    index = {}
    for split, field in (('input', 'used_frames'), ('holdout', 'holdout_frames')):
        index[split] = [dict(row, object_id=family_id, parent_frame_id=parent_by_key[frame_key(row)],
                             present_in_input_sequence=frame_key(row) in sequence_keys)
                        for row in provenance['split'][field]]
    input_keys = [frame_key(row) for row in index['input']]
    heldout_keys = {frame_key(row) for row in index['holdout']}
    if (input_keys != sequence_keys or heldout_keys & set(sequence_keys)
            or {row['parent_frame_id'] for row in index['input']} & {row['parent_frame_id'] for row in index['holdout']}):
        raise ValueError('合成留出进入实际输入序列或派生父帧泄漏')
    # 同时核对每个选中帧的实际像素，防止仅元数据正确而序列内容来自留出帧。
    checked_pixels = 0
    for segment_id, source in enumerate(provenance['source_segments']):
        _, source_pixels = read_sequence_pixels(run.files[f'source_segment_{segment_id}'])
        if len(source_pixels) != source['source_frames']:
            raise ValueError('合成源序列像素帧数与来源记录不一致')
        for row in index['input']:
            if row['segment_index'] == segment_id:
                if not np.array_equal(sequence_pixels[row['sequence_index']], source_pixels[row['segment_frame_index']]):
                    raise ValueError('合成输入实际像素与声明的选中源帧不一致')
                checked_pixels += 1
    evidence = dict(object_id=family_id, object_count=1, derived_segments=len(provenance['source_segments']),
                    counts=dict(source_frames=provenance['split']['source_frames'], input=len(input_keys), holdout=len(heldout_keys)),
                    geometry_source=provenance['geometry_source'], reference_provenance=provenance['reference_provenance'],
                    source_partitions=provenance['source_partitions'], source_segments=provenance['source_segments'],
                    sequence_validation=provenance['sequence_validation'],
                    holdout_parent_frame_ids=provenance['split']['holdout_parent_frame_ids'],
                    heldout_keys_in_sequence=0, parent_frame_overlap=0, selected_frames_pixels_checked=checked_pixels,
                    independent_test_objects=0, ready_for_index_and_loader_checks=True,
                    ready_for_training=False, training_protocol='not_configured',
                    dense_target='not_supplied; frozen PLUS volume uses the same input split',
                    derivative_policy='两段源及冻结参考属于同一解析体模家族，保持同组划分')
    return evidence, index, run.files


def inventory_training_data(real_manifest, synthetic_manifest, data_root, output_dir, *,
                            segmentation_weights=None, prediction_manifest=None):
    """返回 inventory.json 路径。只读原件，输出目录须为新目录，不训练或加载网络。"""
    out = Path(output_dir).resolve()
    real_path, synthetic_path = Path(real_manifest).resolve(), Path(synthetic_manifest).resolve()
    inputs = dict(real_manifest=real_path, synthetic_manifest=synthetic_path,
                  openhrf_adapter=Path(openhrf.__file__).resolve(), training_data_module=Path(__file__).resolve())
    initial = {key: file_record(path, out) for key, path in inputs.items()}
    real, real_index = audit_real_selection(real_path, data_root)
    synthetic, synthetic_index, synthetic_files = audit_synthetic_holdout(synthetic_path)
    inputs.update({f'synthetic_{key}': path for key, path in synthetic_files.items()})
    weights = dict(reconstruction=dict(status='not_supplied', loaded=False),
                   segmentation=dict(status='not_supplied', loaded=False))
    if bool(segmentation_weights) != bool(prediction_manifest):
        raise ValueError('分割权重盘点需同时提供权重文件与预测清单')
    if segmentation_weights:
        weight_path, prediction_path = Path(segmentation_weights).resolve(), Path(prediction_manifest).resolve()
        prediction = json.loads(prediction_path.read_text(encoding='utf-8'))
        record = file_record(weight_path, out)
        if record['sha256'] != prediction['weights_sha256']:
            raise ValueError('本地分割权重与预测清单哈希不一致')
        inputs.update(segmentation_weights=weight_path, prediction_manifest=prediction_path)
        weights['segmentation'] = dict(status='present_hash_matches_prediction_manifest', loaded=False,
                                       file=record, declared_task=prediction['label'], training_set=prediction['training_set'],
                                       license_declaration=prediction['weights_license'],
                                       license_primary_verification='unknown', validation_status=prediction['validation_status'],
                                       reconstruction_use_validated=False)
    records = {key: file_record(path, out) for key, path in inputs.items()}
    if any(records[key] != record for key, record in initial.items()):
        raise ValueError('盘点期间输入清单或实现发生变化')
    for source in real['sources']:
        stat = Path(source['path']).stat()
        if (stat.st_size, stat.st_mtime_ns) != (source['bytes'], source['mtime_ns']):
            raise ValueError('盘点期间实拍源文件大小或修改时间发生变化')
    out.mkdir(parents=True, exist_ok=False)
    artifacts = {}
    for name, rows in dict(real_input=real_index['candidate'], real_holdout=real_index['holdout'],
                           real_excluded=real_index['excluded'], synthetic_input=synthetic_index['input'],
                           synthetic_holdout=synthetic_index['holdout']).items():
        path = out / f'{name}_index.json'
        write_json(path, dict(identity_fields=IDENTITY_FIELDS, frames=rows))
        artifacts[name] = file_record(path, out)
    if records != {key: file_record(path, out) for key, path in inputs.items()}:
        raise ValueError('盘点期间证据文件发生变化')
    report = dict(status='passed', scope='offline_training_inventory_and_holdout_audit', inputs=records, artifacts=artifacts,
                  real=real, synthetic=synthetic, weights=weights,
                  readiness=dict(real_reconstruction_training=False, independent_real_object_test=False,
                                 synthetic_index_and_loader_checks=True, training_executed=False,
                                 reasons=['实拍世界坐标/外参未核实', '对齐密集灰度参考未提供',
                                          '实拍独立标签与原始许可依据未核实', '仅有一个实拍仿体',
                                          '合成训练目标、损失和训练协议尚未配置']),
                  grouping=dict(real_objects=1, analytic_families=1, derived_segments_add_objects=0,
                                independent_real_test_objects=0,
                                policy='实拍四段共享对象组，四帧仅为对象内工程留出；解析体模及派生数据共享合成家族组'),
                  evidence_files_sha256_unchanged=True, raw_source_stat_unchanged=True, raw_source_hashes_recomputed=False,
                  reproduce_command=[sys.executable, '-B', '-m', 'ultrasound.training_data',
                                     '--real-manifest', str(real_path), '--synthetic-manifest', str(synthetic_path),
                                     '--data-root', str(Path(data_root).resolve()), '--out', str(out)] +
                                     (['--segmentation-weights', str(weight_path), '--prediction-manifest', str(prediction_path)]
                                      if segmentation_weights else []))
    report_path = out / 'inventory.json'
    write_json(report_path, report)
    return report_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--real-manifest', required=True, type=Path)
    parser.add_argument('--synthetic-manifest', required=True, type=Path)
    parser.add_argument('--data-root', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--segmentation-weights', type=Path)
    parser.add_argument('--prediction-manifest', type=Path)
    args = parser.parse_args()
    outputs = Path(__file__).resolve().parents[1] / 'outputs'
    if outputs not in args.out.resolve().parents:
        parser.error('--out 须位于本工作树 outputs/ 下的新目录')
    report = inventory_training_data(args.real_manifest, args.synthetic_manifest, args.data_root, args.out,
                                     segmentation_weights=args.segmentation_weights,
                                     prediction_manifest=args.prediction_manifest)
    print(report)


if __name__ == '__main__':
    main()
