import csv
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import h5py
import numpy as np
import SimpleITK as sitk
from PIL import Image

from core.io import read_json, write_image, write_json
from tests import FileTestCase
from ultrasound.delivery import export_package
from ultrasound.evaluation import evaluate_predictions, import_annotations


class MultiOrganDeliveryTests(FileTestCase):
    def test_multiclass_coverage_and_rotated_anisotropic_measurements(self):
        root = self.root
        run = root / 'scan'
        run.mkdir()
        image = sitk.GetImageFromArray(np.ones((3, 4, 5), dtype=np.uint8))
        image.SetSpacing((.5, 2., 3.))
        image.SetOrigin((10., 20., 30.))
        image.SetDirection((0., -1., 0., 1., 0., 0., 0., 0., 1.))
        files = {}
        for key in ('grayscale', 'interpolation_support', 'weight', 'direct_sampling'):
            files[key] = run / f'{key}.mha'
            sitk.WriteImage(image, str(files[key]))
        for key in ('frame_transforms', 'config', 'log'):
            files[key] = run / key
            files[key].touch()
        plus = dict(grid={}, version='test', settings=dict(Interpolation='LINEAR', CompoundingMode='MEAN',
                    FillHoles='OFF'), fused_frames=1, observation={})
        manifest = dict(run_id='scan', coordinate_frame='W', sweep_id=0, plus=plus)
        provenance = dict(source=dict(kind='test', synthetic_source='test'), calibration=dict(source='fixture'),
                          split=dict(source_frames=1, used_frames=[0], holdout_frames=[]))
        loaded = SimpleNamespace(manifest=manifest, provenance=provenance, files=files,
                                 baseline=SimpleNamespace(grayscale=image))
        self.enterContext(patch('ultrasound.delivery.load_plus_run', return_value=loaded))
        folders = []
        for index, name in enumerate(('thyroid', 'nodule')):
            folder = root / name
            folder.mkdir()
            mask = np.zeros((3, 4, 5), dtype=np.uint8)
            mask[1, 1, 1:3] = 1
            write_image(folder / 'mask.mha', mask, image)
            observed = np.ones_like(mask)
            observed[index * 2] = 0
            write_image(folder / 'coverage.mha', observed, image)
            write_json(folder / 'structures.json', dict(branch='B', units='mm', coordinate_frame='W',
                       mesh_coordinates='numeric W', coverage='coverage.mha', structures={
                           name: dict(id=index + 1, mask='mask.mha', coverage='coverage.mha',
                                      status='exported', touches_unknown=False)}))
            folders.append(folder)
        delivery = export_package(run, folders, root / 'delivery')
        package = read_json(delivery)
        with (delivery.parent / package['tables']['structures']).open(encoding='utf-8-sig') as handle:
            rows = list(csv.DictReader(handle))
        np.testing.assert_allclose([float(row['volume_mm3']) for row in rows], [6., 6.])
        self.assertEqual(float(rows[0]['center_x_mm']), 8.)
        self.assertEqual(float(rows[0]['center_y_mm']), 20.75)
        self.assertEqual(rows[1]['within_thyroid_fraction'], '1.0')
        records = read_json(delivery.parent / 'structures.json')
        self.assertNotEqual(records['structures']['thyroid']['coverage'], records['structures']['nodule']['coverage'])
        with (delivery.parent / package['tables']['slices']).open(encoding='utf-8-sig') as handle:
            slices = list(csv.DictReader(handle))
        self.assertEqual(sum(int(row['voxel_count']) for row in slices if row['voxel_count'] != 'NA'), 4)
        self.assertEqual([(r['voxel_count'], r['area_mm2']) for r in slices
                          if r['label_supported_voxels'] == '0'], [('NA', 'NA')] * 2)
        # 同一空掩膜：没有观察依据时不能报零，已复核的空区域才是零。
        empty = np.zeros_like(mask)
        for index, folder in enumerate(folders):
            write_image(folder / 'mask.mha', empty, image)
            write_image(folder / 'coverage.mha', empty + index, image)
        empty_run = export_package(run, folders, root / 'empty')
        with (empty_run.parent / 'tables/structures.csv').open(encoding='utf-8-sig') as file:
            self.assertEqual([r['volume_ml'] for r in csv.DictReader(file)], ['NA', '0.0'])
        with self.assertRaises(ValueError):
            export_package(run, [folders[0], folders[0]], root / 'duplicate')
        self.assertFalse((root / 'duplicate').exists())

    def test_png_import_preserves_missing_frames_and_rejects_invalid_masks(self):
        root = self.root
        template = root / 'predictions.h5'
        with h5py.File(template, 'w') as file:
            file.attrs.update(source_sha256='test-source', sweep_id=0, first_valid_row=1)
            file['frame_id'] = [10, 11, 12]
            file['probability'] = np.zeros((3, 4, 5), dtype=np.float32)
        mask = np.zeros((4, 5), dtype=np.uint8)
        mask[2, 3] = 255
        Image.fromarray(mask).save(root / 'mask.png')
        reference = dict(source='synthetic fixture', source_sha256='test-source', sweep_id=0,
                         first_valid_row=1, label='thyroid', frames=[dict(frame_id=11, mask='mask.png')])
        write_json(root / 'reference.json', reference)
        import_annotations(template, root / 'reference.json', root / 'labels.h5')
        with h5py.File(root / 'labels.h5', 'r') as file:
            self.assertEqual(file['frame_id'][:].tolist(), [11])
            self.assertEqual(file['probability'][0, 2, 3], 1)
            self.assertEqual(file.attrs['label'], 'thyroid')
        mask[0, 0] = 128
        Image.fromarray(mask).save(root / 'mask.png')
        with self.assertRaises(ValueError):
            import_annotations(template, root / 'reference.json', root / 'bad.h5')
        self.assertFalse((root / 'bad.h5').exists())

    def test_reviewed_empty_is_counted_but_uncertain_frames_are_not(self):
        root = self.root
        pred = root / 'predictions.h5'
        with h5py.File(pred, 'w') as file:
            file.attrs.update(source_sha256='s1', sweep_id=2, first_valid_row=1, label='nodule', threshold=.6)
            file['frame_id'] = [598, 599, 600]
            file['probability'] = np.zeros((3, 4, 5), dtype=np.float32)
        frames = [dict(frame_id=i, label_state=s) for i, s in
                  [(598, 'unreviewed'), (599, 'reviewed_empty'), (600, 'low_confidence')]]
        ref = root / 'ref.json'
        write_json(ref, dict(source='reviewer', source_sha256='s1', sweep_id=2,
                             first_valid_row=1, label='nodule', frames=frames))
        import_annotations(pred, ref, root / 'masks.h5')
        with h5py.File(root / 'masks.h5', 'r') as src:
            self.assertEqual(src['frame_id'][:].tolist(), [599])
            self.assertEqual(src['label_state'].asstr()[0], 'reviewed_empty')
            self.assertFalse(src['probability'][:].any())
        result = evaluate_predictions(pred, ref, root / 'score')
        self.assertEqual((result['frames'], result['correctly_empty_frames'], result['skipped_frames']), (1, 1, 2))

    def test_manual_contours_round_trip_and_heldout_frames_stay_out(self):
        template = self.root / 'pred.h5'
        with h5py.File(template, 'w') as f:
            f.attrs.update(source_sha256='s2', sweep_id=2, first_valid_row=10, label='nodule', threshold=.6)
            f['frame_id'] = [599, 614]
            f.create_dataset('probability', (2, 593, 379), dtype='f4')
        frames = [dict(frame_id=599, split='candidate', label_state='labeled', candidate_seen=True,
                       polygons=[[[20, 31], [22, 31], [22, 34], [20, 34]]]),
                  dict(frame_id=614, split='holdout', label_state='reviewed_empty')]
        ref = self.root / 'ref.json'
        write_json(ref, dict(source='example', source_sha256='s2', sweep_id=2,
                             first_valid_row=10, label='nodule', frames=frames))
        path = import_annotations(template, ref, self.root / 'masks.h5')
        with h5py.File(path, 'r') as f:
            self.assertEqual(f['frame_id'][:].tolist(), [599])
            self.assertEqual(f['probability'][0].sum(), 12)
            self.assertTrue(f['probability'][0, 31:35, 20:23].all())
        with self.assertRaisesRegex(ValueError, '独立评价'):
            evaluate_predictions(template, ref, self.root / 'scores')


if __name__ == '__main__':
    unittest.main()
