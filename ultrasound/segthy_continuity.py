"""Select a mask-only ExtraTrees refinement on validation, then score one locked test pair."""
import argparse
import hashlib
import json
import shutil
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import SimpleITK as sitk

from .segthy_baseline import cases, rows
from .segthy_score import read_header, same_grid, scores, write_csv


# Limit growth to tapered ends. A long, thin tail already consumes the pole budget.
POLE_FRACTION = 0.35
POLE_MM = 5.0
GAP_MM = 1.2
CANDIDATES = {'extend_1p2': 1.2, 'extend_2p4': 2.4}


def runs(flags):
    """Half-open runs on the native z axis."""
    edges = np.diff(np.r_[0, flags, 0])
    return list(zip(np.flatnonzero(edges == 1).tolist(), np.flatnonzero(edges == -1).tolist()))


def refine(mask, spacing_z, extension_mm):
    """Use only the original prediction, in z,y,x order. Never grow from a repaired tip."""
    output = mask.copy()
    area = np.count_nonzero(mask, axis=(1, 2))
    active = np.flatnonzero(area)
    if len(active) < 2:
        return output

    # Bridge only the common footprint of both neighbours across a short gap.
    for a, b in runs(area == 0):
        if a and b < len(area) and (b - a) * spacing_z <= GAP_MM + 1e-6:
            output[a:b] = mask[a - 1] & mask[b]

    # Stretch the existing taper along z. Leave the central gland and long tails alone.
    body = np.flatnonzero(area >= POLE_FRACTION * area.max())
    limit = int((POLE_MM + 1e-6) / spacing_z)
    step = int((extension_mm + 1e-6) / spacing_z)
    for sign, shoulder, end in ((-1, body[0], active[0]), (1, body[-1], active[-1])):
        span = abs(end - shoulder)
        extra = min(step, limit - span, end if sign < 0 else len(area) - 1 - end)
        if extra <= 0 or not span:
            continue
        offsets = np.arange(1, span + extra + 1)
        source = shoulder + sign * np.rint(offsets * span / (span + extra)).astype(int)
        target = shoulder + sign * offsets
        # Do not propagate an isolated component across a gap at the pole.
        if area[source].all():
            output[target] |= mask[source]
    return output


def layer_counts(pred, ref):
    return tuple(np.count_nonzero(m, axis=(1, 2)) for m in (pred, ref, pred & ref))


def gap_counts(positive, detected):
    """Internal gaps must have detections on both sides in the same reference run."""
    missed = positive & ~detected
    spans = runs(missed)
    internal = [(a, b) for a, b in spans if a and b < len(positive) and positive[a - 1] and positive[b]]
    return dict(missed=int(missed.sum()), internal_runs=len(internal),
                internal_slices=sum(b - a for a, b in internal),
                longest=max((b - a for a, b in spans), default=0))


def slice_metrics(pred_area, ref_area, overlap):
    positive, present = ref_area > 0, pred_area > 0
    empty = gap_counts(positive, present)
    # A nonempty but disjoint mask also misses the entire gland on that slice.
    missed = gap_counts(positive, overlap > 0)
    return dict(positive=int(positive.sum()), negative=int((~positive).sum()),
                false_positive=int((present & ~positive).sum()),
                disjoint=missed['missed'] - empty['missed'], **missed,
                **{'empty_' + k: v for k, v in empty.items()})


COUNTS = ('positive', 'negative', 'false_positive', 'disjoint', 'missed', 'internal_runs',
          'internal_slices', 'empty_missed', 'empty_internal_runs', 'empty_internal_slices')
MEANS = ('dice', 'iou', 'hd95_mm', 'precision', 'recall', 'volume_diff_fraction',
         'miss_rate', 'empty_miss_rate', 'false_positive_rate', 'longest', 'empty_longest')


def aggregate(records, keys):
    """Counts are totals. Rates, longest runs and 3D scores are equal-weight means."""
    groups = defaultdict(list)
    for row in records:
        groups[tuple(row[k] for k in keys)].append(row)
    result = []
    for group, items in groups.items():
        record = dict(zip(keys, group))
        record['people'] = len({r['volunteer'] for r in items})
        record['lobes'] = sum(r.get('lobes', 1) for r in items)
        record['missing_hd95'] = sum(r.get('missing_hd95', int(r['hd95_mm'] is None)) for r in items)
        for k in COUNTS:
            record[k] = sum(r[k] for r in items)
        for k in MEANS:
            values = [r[k] for r in items if r[k] is not None]
            record[k] = float(np.mean(values)) if values else None
        for k in ('longest', 'empty_longest'):
            record['max_' + k] = max(r.get('max_' + k, r[k]) for r in items)
        result.append(record)
    return result


def measure(pred, ref, spacing, counts):
    metric = scores(pred, ref, spacing)
    metric.update(slice_metrics(*counts))
    for name, num, den in [('miss_rate', 'missed', 'positive'),
                           ('empty_miss_rate', 'empty_missed', 'positive'),
                           ('false_positive_rate', 'false_positive', 'negative'),
                           ('precision', 'intersection', 'pred_voxels'),
                           ('recall', 'intersection', 'manual_voxels')]:
        metric[name] = metric[num] / metric[den] if metric[den] else None
    metric['volume_diff_fraction'] = (metric['pred_voxels'] / metric['manual_voxels'] - 1
                                      if metric['manual_voxels'] else None)
    return metric


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def generate(data, baseline, folder, scans, methods):
    # Complete inference for the whole split before opening any reference masks.
    for name in ('baseline', *methods):
        (folder / name).mkdir()
    for r in scans:
        filename = r['key'] + '.nii.gz'
        source = baseline / filename
        im = sitk.ReadImage(str(source))
        if not same_grid(im, read_header(data / r['image'])):
            raise ValueError('Baseline grid mismatch: ' + r['key'])
        raw = sitk.GetArrayViewFromImage(im)
        if raw.min() < 0 or raw.max() > 1 or not np.issubdtype(raw.dtype, np.integer):
            raise ValueError('Expected a binary prediction: ' + r['key'])
        shutil.copyfile(source, folder / 'baseline' / filename)
        for name, mm in methods.items():
            result = refine(raw, im.GetSpacing()[2], mm)
            mask = sitk.GetImageFromArray(result.astype(np.uint8, copy=False))
            mask.CopyInformation(im)
            sitk.WriteImage(mask, str(folder / name / filename), True)
        print('saved', folder.name, r['key'], flush=True)


def evaluate(data, baseline, out, scans, split, methods):
    folder = out / split
    folder.mkdir()
    group = [r for r in scans if r['split'] == split]
    generate(data, baseline, folder, group, methods)
    lobes, layers = [], []
    for r in group:
        im = read_header(data / r['image'])
        label = sitk.ReadImage(str(data / r['label']))
        if not same_grid(im, label):
            raise ValueError('Manual grid mismatch: ' + r['key'])
        ref = sitk.GetArrayViewFromImage(label) == 1
        del label
        for name in ('baseline', *methods):
            path = folder / name / (r['key'] + '.nii.gz')
            image = sitk.ReadImage(str(path))
            if not same_grid(im, image):
                raise ValueError('Prediction grid mismatch: ' + r['key'])
            pred = sitk.GetArrayViewFromImage(image) == 1
            del image
            counts = layer_counts(pred, ref)
            metric = measure(pred, ref, im.GetSpacing(), counts)
            identity = dict(split=split, method=name, volunteer=r['volunteer'], side=r['side'], key=r['key'])
            lobes.append(dict(**identity, **metric, image=r['image'], manual=r['label'],
                              prediction=path.relative_to(out).as_posix(), sha256=digest(path),
                              spacing_xyz_mm=' '.join(map(str, im.GetSpacing()))))
            layers.extend(dict(**identity, z=z, predicted=int(p), manual=int(m), intersection=int(i))
                          for z, (p, m, i) in enumerate(zip(*counts)))
            print('scored', split, name, r['key'], metric['missed'], metric['dice'], flush=True)
            del pred
        del ref
    people = aggregate(lobes, ['split', 'method', 'volunteer'])
    summary = aggregate(people, ['split', 'method'])
    for name, values in [('slices', layers), ('lobes', lobes), ('people', people), ('summary', summary)]:
        write_csv(folder / (name + '.csv'), values)
    return summary


def improves(base, candidate):
    return (not candidate['missing_hd95'] and not base['missing_hd95']
            and candidate['miss_rate'] < base['miss_rate']
            and candidate['empty_miss_rate'] < base['empty_miss_rate']
            and candidate['internal_slices'] <= base['internal_slices']
            and candidate['missed'] + candidate['false_positive'] < base['missed'] + base['false_positive']
            and candidate['dice'] >= base['dice'] and candidate['iou'] >= base['iou']
            and candidate['hd95_mm'] <= base['hd95_mm'])


def choose(summary):
    if {row['split'] for row in summary} != {'validation'}:
        raise ValueError('Selection requires validation only')
    base = next(r for r in summary if r['method'] == 'baseline')
    # Keep an experimental comparator even if none qualify to replace the baseline.
    return min((r for r in summary if r['method'] != 'baseline'),
               key=lambda r: (not improves(base, r), r['missed'] + r['false_positive'],
                              r['miss_rate'], -r['dice'], r['hd95_mm'], CANDIDATES[r['method']]))


def run(phase, data, baseline, out):
    scans = cases(data)
    fit = json.loads((baseline / 'fit.json').read_text(encoding='utf8'))
    if fit['model'] != 'ExtraTreesClassifier' or sorted(fit['train']) != sorted(
            r['key'] for r in scans if r['split'] == 'train'):
        raise ValueError('Expected ExtraTrees fitted on the training lobes only')
    lock_path = out / 'lock.json'
    summary_path = out / 'validation/summary.csv'
    inputs = dict(baseline=str(baseline.resolve()), fit_sha256=digest(baseline / 'fit.json'),
                  split_files={k: digest(data / 'splits' / k) for k in ('inventory.csv', 'volunteers.csv')},
                  code_sha256=digest(Path(__file__)), pole_fraction=POLE_FRACTION, pole_mm=POLE_MM,
                  gap_mm=GAP_MM, candidates_mm=CANDIDATES)
    if phase == 'select':
        out.mkdir(parents=True, exist_ok=False)
        shutil.copyfile(baseline / 'fit.json', out / 'fit.json')
        shutil.copyfile(data / 'splits/quarantine.csv', out / 'excluded.csv')
        summary = evaluate(data, baseline, out, scans, 'validation', CANDIDATES)
        winner = choose(summary)
        base = next(r for r in summary if r['method'] == 'baseline')
        method = winner['method']
        lock = dict(locked_utc=datetime.now(timezone.utc).isoformat(), inputs=inputs,
                    validation_sha256=digest(summary_path), selected=method, extension_mm=CANDIDATES[method],
                    validation_pass=improves(base, winner),
                    rule='Prefer lower miss rates (zero intersection and empty), lower missed + FP, '
                         'no increase in internal missed slices or HD95, no loss of Dice or IoU. '
                         'Rank by missed + FP, mean miss rate, Dice, HD95, then shorter extension. '
                         'Keep baseline if gains do not hold for both splits and individual test subjects.',
                    axis='native z, zero based', missed='manual > 0 and intersection == 0',
                    empty_missed='manual > 0 and predicted == 0', false_positive='manual == 0 and predicted > 0',
                    internal='missed run bounded by detections within one contiguous positive reference run',
                    averaging='counts summed; rates, longest and 3D metrics averaged per lobe then per person')
        lock_path.write_text(json.dumps(lock, indent=2), encoding='utf8')
        print('locked', method, lock['validation_pass'])
        return

    lock = json.loads(lock_path.read_text(encoding='utf8'))
    if inputs != lock['inputs'] or digest(summary_path) != lock['validation_sha256']:
        raise ValueError('Locked inputs or validation summary changed')
    name = lock['selected']
    if lock['extension_mm'] != CANDIDATES[name]:
        raise ValueError('Unexpected extension')
    # Exclusive creation in evaluate prevents a second test pass in this experiment.
    summary = evaluate(data, baseline, out, scans, 'test', {name: lock['extension_mm']})
    base = next(r for r in summary if r['method'] == 'baseline')
    candidate = next(r for r in summary if r['method'] == name)
    print('test group meets criteria:', improves(base, candidate))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=['select', 'test'])
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--baseline', type=Path, required=True, help='ExtraTrees mask directory with fit.json')
    parser.add_argument('--out', type=Path, required=True, help='New experiment directory for select')
    args = parser.parse_args()
    run(args.phase, args.data, args.baseline, args.out)
