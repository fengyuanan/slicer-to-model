import csv
import os
import subprocess
import sys
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np
import SimpleITK as sitk

from core.io import read_json, write_json
from core.metrics import mask_metrics
from .phantom import structures
from .reconstruction import KernelConfig, difference


def benchmark(out, *, count=31, scenarios=('nonuniform',), orders=('forward',), ablations=False,
              spacing_factors=(1.1,), spacing=1., seed=42, plus=None, ct=None, ct_mask=None):
    out.mkdir(parents=True, exist_ok=False)
    variants = {'nearest': ('nearest', {}), 'linear': ('linear', {}), 'fixed_kernel': ('kernel', {}),
                'adaptive': ('adaptive', {})}
    if ablations:
        variants.update(adaptive_edge=('adaptive', dict(edge_strength=0.5)),
                        adaptive_density=('adaptive', dict(density_strength=0.5)),
                        adaptive_all=('adaptive', dict(edge_strength=0.5, density_strength=0.5)))
    report = dict(seed=seed, count=count, spacing_mm=spacing, source_ct=str(ct) if ct else None,
                  precision_scope='analytic digital phantom' if ct is None else 'geometric CT reslices',
                  cases=[], failed=[], common_domain='intersection of observation masks for each scenario',
                  memory_scope='one fresh process per case; lifetime peak through grayscale export, before label fusion')
    if ct_mask:
        report['label_reference'] = 'same-source CT mask; project label fusion uses each branch observation mask'
    rows = []
    domains = defaultdict(list)
    for scenario in scenarios:
        for order in orders:
            for variant, (method, settings) in variants.items():
                factors = spacing_factors if method == 'adaptive' else (1.1,)
                for factor in factors:
                    name = f'{scenario}-{variant}-{order}-{factor:g}'
                    case = out / name
                    config = asdict(KernelConfig(spacing_factor=factor, **settings))
                    config_path = out / (name + '.json')
                    write_json(config_path, config)
                    args = [sys.executable, '-B', '-m', 'ultrasound', 'demo', '--count', str(count),
                            '--sampling', scenario, '--method', method, '--kernel-config', str(config_path),
                            '--holdout', '1', '--spacing', str(spacing), '--order', order, '--seed', str(seed),
                            '--out', str(case)]
                    if plus:
                        args += ['--plus', str(Path(plus).resolve())]
                    if ct:
                        args += ['--ct', str(Path(ct).resolve())]
                        if ct_mask:
                            label_name, mask_path = ct_mask
                            args += ['--ct-mask', f'{label_name}={mask_path.resolve()}']
                    else:
                        args += ['--fuse-labels']
                    start = perf_counter()
                    completed = subprocess.run(args, capture_output=True, text=True, encoding='utf-8',
                                               env=dict(os.environ, PYTHONUTF8='1'))
                    (out / (name + '.log')).write_text(completed.stdout + completed.stderr, encoding='utf-8')
                    record = dict(name=name, command=args, exit_code=completed.returncode,
                                  end_to_end_seconds=perf_counter()-start, parameters=config)
                    report['cases'].append(record)
                    if completed.returncode:
                        report['failed'].append(name)
                        print(f'{name} | failed; see log', flush=True)
                        write_json(out / 'benchmark.json', report)
                        continue
                    manifest = read_json(case / 'manifest.json')
                    metrics = manifest['metrics'][0]
                    row = dict(scenario=scenario, variant=variant, order=order, spacing_factor=factor,
                               run=name, observed_fraction=metrics['coverage_fraction'],
                               reference_mae_observed=metrics['reference_mae'], holdout_mae=metrics['holdout_mae'],
                               fusion_seconds=metrics['wall_seconds'],
                               update_median_seconds=manifest['performance_A']['update_median_seconds'],
                               update_p95_seconds=manifest['performance_A']['update_p95_seconds'],
                               process_peak_memory_bytes=manifest['performance_A']['process_peak_memory_bytes'],
                               end_to_end_seconds=record['end_to_end_seconds'])
                    if ct is None:
                        label = sitk.GetArrayFromImage(sitk.ReadImage(str(case / 'fused_A/structures/nodule.mha'))) != 0
                        grid = manifest['grid']
                        x, y, z = [grid['origin_xyz_mm'][d] + np.arange(n) * spacing
                                   for d, n in enumerate(grid['size_xyz'])]
                        truth = structures(x[None, None, :], y[None, :, None], z[:, None, None])['nodule']
                        scores = mask_metrics(label, truth, spacing)
                        row.update(dice_full_grid=scores['dice'], volume_diff_fraction=scores['volume_diff_fraction'])
                        for key in ('assd_mm', 'hd95_mm', 'centroid_error_mm'):
                            if key in scores:
                                row[key] = scores[key]
                        observed = sitk.GetArrayFromImage(sitk.ReadImage(str(case / 'coverage_A.mha'))) != 0
                        row['nodule_reference_coverage'] = float((truth & observed).sum() / truth.sum()) if truth.any() else None
                    elif ct_mask:
                        row['label'] = manifest['ct_target']['label']
                        for branch in manifest['branches']:
                            ref = read_json(case / f'fused_{branch}/fusion.json')['ct_reference']
                            prefix = '' if branch == 'A' else 'branch_b_'
                            row[prefix + 'reference_coverage'] = ref['reference_coverage']
                            for region in ('full_grid', 'observed'):
                                for key in ('dice', 'iou', 'assd_mm', 'hd95_mm', 'centroid_error_mm', 'volume_diff_fraction'):
                                    row[f'{prefix}{key}_{region}'] = ref[region].get(key)
                    rows.append(row)
                    domains[scenario].append(row)
                    write_json(out / 'benchmark.json', report)
                    print(f'{name} | done | MAE {row["reference_mae_observed"]:.4g}', flush=True)
    for scenario, records in domains.items():
        common = None
        for row in records:
            coverage = sitk.GetArrayFromImage(sitk.ReadImage(str(out / row['run'] / 'coverage_A.mha'))) != 0
            common = coverage if common is None else common & coverage
        forward = {(row['variant'], row['spacing_factor']): row for row in records if row['order'] == 'forward'}
        for row in records:
            case = out / row['run']
            volume = sitk.GetArrayFromImage(sitk.ReadImage(str(case / 'volume_A.mha')))
            truth = sitk.GetArrayFromImage(sitk.ReadImage(str(case / 'reference.mha')))
            metrics = difference(volume, truth, common)
            row.update(common_voxels=metrics['samples'], reference_mae_common=metrics['mae'])
            base = forward.get((row['variant'], row['spacing_factor']))
            if base:
                reference = sitk.GetArrayFromImage(sitk.ReadImage(str(out / base['run'] / 'volume_A.mha')))
                row['order_mae_common'] = difference(volume, reference, common)['mae']
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (out / 'comparison.csv').open('w', encoding='utf-8', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    report['metrics'] = rows
    write_json(out / 'benchmark.json', report)
    print(f'{out} | {len(rows)} completed | {len(report["failed"])} failed')
    return report
