"""SegThy gland-only, non-neural ExtraTrees baseline."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import scipy.ndimage as ndi
import SimpleITK as sitk

STEP = 6
SEED = 20261218


def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def cases(data):
    assignments = {r['volunteer']: r['split'] for r in rows(data/'splits/volunteers.csv')}
    scans = []
    for r in rows(data/'splits/inventory.csv'):
        if (r['modality'], r['source'], r['status']) != ('US', 'manual', 'use'):
            continue
        if r['split'] != assignments[r['volunteer']] or r['label_state'] != 'ok':
            raise ValueError(r['image'])
        side = Path(r['image']).stem.split('_')[-2]
        if side not in ('left', 'right'):
            raise ValueError(side)
        scans.append(dict(r, side=side, key=r['volunteer']+'_'+side))
    if len({r['key'] for r in scans}) != len(scans) or not scans:
        raise ValueError('Missing or duplicate volunteer/lobe')
    return scans


def features(image, side):
    # Each voxel of the coarse grid represents a block centred at its physical origin.
    small = sitk.BinShrink(image, [STEP]*3)
    v = sitk.GetArrayFromImage(small).astype('f')
    v /= max(1., np.percentile(v[v > 0], 95))
    z, y, x = np.indices(v.shape, dtype='f')
    if side == 'right':
        x = v.shape[2] - 1 - x
    cols = [z/v.shape[0], y/v.shape[1], x/v.shape[2], v]
    for radius in (1, 3, 6):
        mean = ndi.gaussian_filter(v, radius)
        std = np.sqrt(np.maximum(0, ndi.gaussian_filter(v*v, radius) - mean*mean))
        cols.extend([mean, std, v-mean, ndi.gaussian_gradient_magnitude(v, radius)])
        if radius == 3:
            for axis in range(3):
                for offset in (-7, 7):
                    shift = [0, 0, 0]
                    shift[axis] = -offset if side == 'right' and axis == 2 else offset
                    cols.append(ndi.shift(mean, shift, order=0, mode='nearest') - mean)
    return small, np.stack(cols, axis=-1), (v > 0)


def fit(data, train):
    from sklearn.ensemble import ExtraTreesClassifier

    rng = np.random.default_rng(SEED)
    xs, ys = [], []
    for r in train:
        im = sitk.ReadImage(str(data/r['image']))
        label = sitk.ReadImage(str(data/r['label']))
        if not label.IsSameImageGeometryAs(im, 1e-4, 1e-5):
            raise ValueError(r['image'])
        grid, X, valid = features(im, r['side'])
        truth = sitk.GetArrayFromImage(sitk.Resample(label, grid, sitk.Transform(), sitk.sitkNearestNeighbor)) == 1
        for target, count in [(True, 3000), (False, 12000)]:
            candidates = np.flatnonzero(valid & (truth == target))
            ix = rng.choice(candidates, min(count, len(candidates)), replace=False)
            xs.append(X.reshape(-1, X.shape[-1])[ix])
            ys.append(truth.ravel()[ix])
        print('fit sample', r['key'], flush=True)
    model = ExtraTreesClassifier(n_estimators=64, min_samples_leaf=18, max_depth=22,
                                 random_state=SEED, n_jobs=4)
    return model.fit(np.concatenate(xs), np.concatenate(ys))


def predict(model, image, side):
    grid, X, valid = features(image, side)
    score = np.zeros(valid.shape, dtype='f')
    score[valid] = model.predict_proba(X[valid])[:, 1]
    score = ndi.gaussian_filter(score, 1.25)
    cc, count = ndi.label(score >= .5)
    if count:
        largest = 1 + np.bincount(cc.ravel())[1:].argmax()
        score[~ndi.binary_dilation(cc == largest, iterations=2)] = 0
    # Interpolate on the original image's physical grid, never on a label-derived ROI.
    prob = sitk.GetImageFromArray(score)
    prob.CopyInformation(grid)
    return sitk.Resample(prob, image, sitk.Transform(), sitk.sitkLinear) >= .5


def main():
    import sklearn

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    scans = cases(args.data)
    train = [r for r in scans if r['split'] == 'train']
    out = args.out/'baseline'
    out.mkdir(parents=True, exist_ok=False)
    model = fit(args.data, train)
    info = dict(sklearn=sklearn.__version__, model='ExtraTreesClassifier', parameters=model.get_params(),
                step=STEP, threshold=.5, train=[r['key'] for r in train])
    (out/'fit.json').write_text(json.dumps(info, indent=2), encoding='utf-8')
    for r in scans:
        if r['split'] == 'train':
            continue
        image = sitk.ReadImage(str(args.data/r['image']))
        pred = predict(model, image, r['side'])
        sitk.WriteImage(pred, str(out/(r['key']+'.nii.gz')), True)
        print('predicted', r['split'], r['key'], flush=True)


if __name__ == '__main__':
    main()
