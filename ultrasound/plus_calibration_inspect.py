"""Inspect matching raw data and saved publisher sources, then emit blank calibration templates."""

import argparse
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial.transform import Rotation

from core.io import digest, read_json, write_json
from .openhrf import IMAGE, REVISION, read_rows, read_sweep
from .plus_handoff import audit_selection


def rotation_checks(file, source):
    """Compare nominal tilts in the recorded body axes without fitting a transform."""
    zero = source['sweep_id']
    ids = np.unique(read_rows(file['custom/sweep_index']))
    if not np.array_equal(ids, np.arange(2 * zero + 1)):
        raise ValueError('TUM sweep indices disagree with the symmetric angle schedule')
    means, counts = {}, {}
    for i in ids.tolist():
        sweep = read_sweep(file, i, 0, None, source['max_pose_gap_s'])
        valid = sweep.end_poses[sweep.reasons == 'ok']
        means[i] = Rotation.from_matrix(valid[:, :3, :3]).mean()
        counts[i] = len(valid)
    rows = []
    for i, mean in means.items():
        if i == zero:
            continue
        # 同一文件相对 0° 的姿态差可消去未知的共同参考系旋转。
        target = Rotation.from_euler('x', (i - zero) * 5, degrees=True)
        relative = means[zero].inv() * mean
        inverse_case = means[zero] * mean.inv()
        rows.append(dict(sweep_id=i, valid_frames=counts[i], nominal_deg=(i - zero) * 5,
                         local_rotation_vector_deg=relative.as_rotvec(degrees=True).tolist(),
                         difference_deg=float(np.degrees((target.inv() * relative).magnitude())),
                         inverted_difference_deg=float(np.degrees((target.inv() * inverse_case).magnitude()))))
    return dict(zero_sweep=zero, zero_valid_frames=counts[zero], comparisons=rows)


def pixel_checks(file, source):
    xyz = read_rows(file[IMAGE+'coordinates']).astype(float) * 1000
    m = np.asarray(source['T_I_from_original_pixel'])
    v, u = np.indices(xyz.shape[:2])
    affine = m[:3, 3] + u[..., None] * m[:3, 0] + v[..., None] * m[:3, 1]
    elements = read_rows(file['probe/probe_geometry']).astype(float) * 1000
    return dict(probe=file['probe/name'].asstr()[()], subject=file['metadata/subject/id'].asstr()[()],
                element_count=len(elements), mean_pitch_mm=float(np.diff(elements[:, 0]).mean()),
                pixel_count=int(u.size), spacing_uv_mm=np.linalg.norm(m[:3, :2], axis=0).tolist(),
                origin_xyz_mm=m[:3, 3].tolist(), first_active_xyz_mm=xyz[source['first_valid_row'], 0].tolist(),
                max_grid_residual_mm=float(np.linalg.norm(affine - xyz, axis=-1).max()))


def inspect_sources(selection, data, sources, out, unrelated_calibration=None, *, review=None, calibration_gate=None):
    inputs = out/'inputs'
    inputs.mkdir()
    report = audit_selection(selection.resolve(), data, inputs, review=review, calibration_gate=calibration_gate)
    report['pose_cache_sha256'] = digest(inputs/'source_poses_unverified.npz')
    write_json(inputs/'manifest.json', report)
    manifest = read_json(selection)
    public = read_json(sources/'manifest.json')
    for record in public:
        if record['status'] == 'fetched' and digest(sources/record['file']) != record['sha256']:
            raise ValueError('发布方来源快照哈希不符')
    snapshots = {r['file']: r for r in public if r['status'] == 'fetched'}
    latest = read_json(sources/'hf_current_info.json')['sha']
    for name, rev in [('hf_tree.json', REVISION), ('README.md', REVISION),
                      ('hf_current_tree.json', latest), ('hf_current_README.md', latest)]:
        if f'/{rev}/' not in snapshots[name]['url']:
            raise ValueError(f'Unexpected publisher revision for {name}')
    tree = read_json(sources/'hf_tree.json')
    published = {Path(r['path']).name: r['lfs']['oid'] for r in tree if '/thyroid_phantom/' in r['path']}
    current = {Path(r['path']).name: r['lfs']['oid'] for r in read_json(sources/'hf_current_tree.json')
               if '/thyroid_phantom/' in r['path']}
    expected = {f'{axis}_scan_{n}.hdf5': sid for axis, sid in [('transverse', 2), ('longitudinal', 3)] for n in (1, 2)}
    if {s['file']: s['sweep_id'] for s in manifest['inputs']} != expected:
        raise ValueError('The four frozen TUM zero tilt sweeps are required')
    local = []
    for source in manifest['inputs']:
        if published.get(source['file']) != source['source_sha256'] or current.get(source['file']) != source['source_sha256']:
            raise ValueError('冻结输入与发布方原始载荷哈希不符')
        with h5py.File(data/source['file'], 'r') as file:
            names, possible_matrices = [], []

            def visit(name, obj):
                names.append(name)
                if isinstance(obj, h5py.Dataset) and (obj.shape in ((4, 4), (3, 4)) or
                        any(word in name.lower() for word in ('extrinsic', 'calib', 'world_frame', 'base_frame'))):
                    possible_matrices.append(name)

            file.visititems(visit)
            attributes = {}
            for key in ('metadata/probe_pose/translation', 'metadata/probe_pose/rotation', 'metadata/probe_pose/timestamps',
                        'metadata/probe_pose/start_time_offset', 'tracks/track_0/data/image/coordinates'):
                attributes[key] = {k: str(v) for k, v in file[key].attrs.items()}
            local.append(dict(file=source['file'], source_sha256=source['source_sha256'],
                root_attributes={k: str(v) for k, v in file.attrs.items()}, fields=names,
                pixel_checks=pixel_checks(file, source), rotation_checks=rotation_checks(file, source),
                possible_transform_fields=possible_matrices, pose_attributes=attributes,
                pose_time_offset_s=float(file['metadata/probe_pose/start_time_offset'][()]),
                quaternion_order=file['metadata/probe_pose/rotation_representation'].asstr()[()],
                original_pixel_affine_mm=source['T_I_from_original_pixel'], shape_yx=source['shape_yx'],
                first_valid_row=source['first_valid_row'],
                transmit_initial_time_s=float(read_rows(file['tracks/track_0/scan/initial_times'])[0]),
                sound_speed_m_per_s=float(file['tracks/track_0/scan/sound_speed'][()])))
    templates = out/'templates'
    templates.mkdir()
    ordered = sorted(manifest['inputs'], key=lambda s: list(expected).index(s['file']))
    bindings = [dict(source_sha256=s['source_sha256'], sweep_id=s['sweep_id'], file=s['file'],
                    tracking_reference_id=None, mounting_id=None, source=None, T_W_from_tracking_reference=None)
                for s in ordered]
    calibration = dict(calibration_id=None, source=None, units='mm', world_frame=None, pose_frame=None,
        pixel_coordinates='original_zero_based_uv', T_E_from_I=None, fit_records_source=None, fit_observations=None, bindings=bindings)

    def observation(source):
        return dict(observation_id=None, landmark_id=None, role='validation', source_sha256=source['source_sha256'],
                    sweep_id=source['sweep_id'], frame_id=None, timestamp_s=None, pixel_uv=[None, None])

    independent = dict(source=None, units='mm', world_frame=None, calibration_id=None,
        pixel_coordinates='original_zero_based_uv', points=[dict(**observation(ordered[0]),
            world_xyz_mm=[None]*3, reference_source=None, reference_acquisition_id=None)])
    crossing = dict(source=None, units='mm', world_frame=None, calibration_id=None, pixel_coordinates='original_zero_based_uv',
        pairs=[dict(landmark_id=None, role='validation', a=observation(ordered[0]), b=observation(ordered[2]))])
    write_json(templates/'first_sweep_calibration.json', dict(calibration, bindings=bindings[:1]))
    write_json(templates/'calibration.json', calibration)
    write_json(templates/'independent_points.json', independent)
    write_json(templates/'cross_sweep_points.json', crossing)
    write_json(templates/'field_notes.json', dict(
        template_rows='Editable slots, not a required number of points. Add or remove rows to match actual independent measurements.',
        first_sweep='Use first_sweep_calibration.json with independent_points.json for transverse_scan_1 sweep 2. Leave out --cross-sweep. Partial metrics never release fusion.',
        matrices='For end_effector use T_E_from_I or T_E_from_P and T_P_from_I. For probe use T_P_from_I without T_E_from_P. Use right-handed rigid 4x4 matrices, column vectors and mm. Each binding maps that source tracking reference into W.',
        pairs='Set a and b to two observations of one confirmed landmark, one transverse and one longitudinal. Copy the corresponding source_sha256 and sweep_id from calibration.json. Repeat for observed overlaps only.',
        provenance='source fields name the actual original calibration, instrument or publisher record. Matrix identity requires source confirmation.',
        pixels='Original stored B-mode (u=column, v=row), zero-based. Cropped v must be converted by adding first_valid_row=10.',
        timestamps='Copy exact source frame_time_s from inputs/source_poses_unverified.npz or the frozen selection.',
        fit_observations='List actual fitted observations with observation_id, landmark_id, source_sha256, sweep_id, frame_id and pixel_uv. Unknown is null; an empty list requires fit_records_source to establish disjoint original fitting data.',
        tolerance='An optional explicit mm tolerance controls pass/fail. Without it only point errors are measured.',
        independence='Reusing an observation in separate independent-coordinate and cross-sweep reports is allowed. Repeated observations within one metric are rejected.',
        available_frames=str((inputs/'candidate_index.json').resolve())))
    rejected = []
    if unrelated_calibration is not None:
        rejected.append(dict(path=str(unrelated_calibration.resolve()), sha256=digest(unrelated_calibration),
            status='unmatched_acquisition', reason='TrackedForearm-005 / NDI source differs from TUM KUKA LBR / L11-5gH; not applicable to these source hashes.'))
    tilts = [row for item in local for row in item['rotation_checks']['comparisons']]
    angle_check = dict(method='Compare mean rotations of synchronized samples to the same-file zero sweep. Nominal local Rx in 5 degree steps. No fitting, no images, no shared world assumed.',
        limitation='Relative orientation diagnostic only. Cannot locate the acoustic origin or identify the tracked body or mount.',
        comparisons=len(tilts), valid_pose_samples=sum(item['rotation_checks']['zero_valid_frames'] for item in local)
            + sum(t['valid_frames'] for t in tilts),
        rms_deg=float(np.sqrt(np.mean([t['difference_deg']**2 for t in tilts]))),
        max_deg=max(t['difference_deg'] for t in tilts),
        inverted_rms_deg=float(np.sqrt(np.mean([t['inverted_difference_deg']**2 for t in tilts]))))
    findings = dict(status='blocked_missing_calibration_and_validation_points',
        fixed_revision=REVISION, compared_snapshot_revision=latest, relative_tilt_check=angle_check,
        matched_files=len(local), matched_sha256_fixed_and_current_release=True, local_files=local,
        local_companions=[str(p) for p in data.iterdir() if p.is_file() and p.suffix.lower() not in ('.hdf5', '.h5')],
        publisher_sources=str(sources.resolve()), source_manifest_sha256=digest(sources/'manifest.json'),
        publisher_common_reference_claim='Both frozen and current README state phantom not moved and tracking calibrated between scans; no explicit numeric image-to-pose transform or named common reference found in inspected sources.',
        frame_semantics_conflict='Acquisition README and HDF5 root identify end-effector. The transducer tip wording matches generic zea 0.1.4 field definitions. TCP setup and applied transforms are unverified.',
        verified_conventions=dict(pose_translation='metres in source; converted to mm once', image_coordinates='metres in source; original padded pixel coordinates converted to mm once',
            quaternions='xyzw', pose_clock='timestamps + start_time_offset', image_clock='cumulative preceding transmit intervals, independently per file',
            pixel_origin='Original (0,0) at x=-19.200000911951065 mm, y=0, z=0; first valid row 10'),
        usable_fixed_extrinsic=None, common_world_verified=False, rejected_local_calibrations=rejected,
        validation_status='See separate calibration_check.json for measured point counts and errors.',
        required_evidence=['Which body/reference the pose stream represents and whether image-to-probe or probe-to-end transforms are already applied.',
            'Source-bound numeric image-to-pose transform and each file reference-to-common-world transform, with mounting and acquisition provenance.',
            'Independent measured image/world point observations and fitting-record separation.',
            'Human-confirmed transverse/longitudinal same-landmark pixels with joint source keys and original times.'])
    write_json(out/'source_review.json', findings)
    return findings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--selection', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--sources', type=Path, required=True, help='Saved publisher sources with checksums')
    parser.add_argument('--unrelated-calibration', type=Path)
    parser.add_argument('--review', type=Path)
    parser.add_argument('--calibration-gate', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    if Path(__file__).resolve().parents[1]/'outputs' not in out.parents:
        parser.error('--out 必须位于本工作树 outputs/ 下')
    out.mkdir(parents=True)
    inspect_sources(args.selection.resolve(), args.data, args.sources, out, args.unrelated_calibration,
                    review=args.review, calibration_gate=args.calibration_gate)
    print(f'{out} | 四份来源匹配，实拍空间标定及验证点待补齐，模板已输出')


if __name__ == '__main__':
    main()
