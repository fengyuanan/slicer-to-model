import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pyvista as pv
import SimpleITK as sitk

from core.io import read_json
from core.mesh import field_mesh
from ultrasound.segmentation import export_masks


class SegmentationMeshTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.run_dir = Path(temp.name)
        self.output = self.run_dir / 'structures'
        self.shape = (24, 24, 24)
        coverage = sitk.GetImageFromArray(np.ones(self.shape, dtype=np.uint8))
        coverage.SetSpacing((0.8, 1.3, 2.1))
        coverage.SetOrigin((20., -10., 4.))
        coverage.SetDirection((0., -1., 0., 1., 0., 0., 0., 0., 1.))
        sitk.WriteImage(coverage, str(self.run_dir / 'coverage_A.mha'))

    def test_two_overlapping_masks_extract_once_and_keep_raw_files(self):
        z, y, x = np.ogrid[:24, :24, :24]
        thyroid = (z - 12)**2 + (y - 12)**2 + (x - 12)**2 <= 9**2
        nodule = (z - 12)**2 + (y - 12)**2 + (x - 15)**2 <= 3**2
        masks = dict(thyroid=thyroid, nodule=nodule, carotid=np.zeros(self.shape, dtype=bool))
        with patch('ultrasound.segmentation.field_mesh', wraps=field_mesh) as extract:
            export_masks(self.run_dir, masks, 'synthetic', self.output, branch='A', reduction=.5)
        self.assertEqual(extract.call_count, 2)

        structures = read_json(self.output / 'structures.json')['structures']
        for name, mask in (('thyroid', thyroid), ('nodule', nodule)):
            with self.subTest(name=name):
                record = structures[name]
                raw, reduced = (pv.read(self.output / record[key]) for key in ('raw_stl', 'stl'))
                report = record['mesh_reduction']
                self.assertEqual(report['status'], 'reduced')
                self.assertEqual(raw.n_cells, report['raw']['faces'])
                self.assertEqual(reduced.n_cells, report['candidate']['faces'])
                self.assertLess(reduced.n_cells, raw.n_cells)
                self.assertEqual(report['raw']['components'], 1)
                self.assertEqual(report['candidate']['components'], 1)
                self.assertEqual(report['candidate']['component_euler'], report['raw']['component_euler'])
                np.testing.assert_allclose(np.asarray(raw.bounds).reshape(3, 2).T, record['bbox_world_mm'], atol=1e-5)
                np.testing.assert_array_equal(sitk.GetArrayFromImage(sitk.ReadImage(str(self.output / record['mask']))), mask)
                error = report['surface_error']
                self.assertEqual(error['hd95_mm'], max(error[key]['p95_mm'] for key in ('raw_to_reduced', 'reduced_to_raw')))
                self.assertGreaterEqual(error['sampled_max_mm'], error['hd95_mm'])
        self.assertEqual(structures['carotid']['status'], 'empty_in_coverage')
        self.assertFalse((self.output / 'carotid.stl').exists())

    def test_decimation_losing_small_component_delivers_raw(self):
        mask = np.zeros(self.shape, dtype=bool)
        mask[3:13, 3:13, 3:13] = True
        mask[17:20, 17:20, 17:20] = True
        raw_path = self.output / 'thyroid_raw.stl'

        def drop_small(mesh, reduction, *, preserve_topology):
            self.assertTrue(raw_path.is_file())
            self.assertTrue(preserve_topology)
            return mesh.connectivity('largest', label_regions=False)

        with patch.object(pv.PolyData, 'decimate_pro', drop_small):
            export_masks(self.run_dir, {'thyroid': mask}, 'synthetic', self.output, branch='A', reduction=.5)
        report = read_json(self.output / 'structures.json')['structures']['thyroid']['mesh_reduction']
        self.assertEqual(report['status'], 'fallback_raw')
        self.assertEqual(report['reason'], 'component_topology_changed')
        self.assertEqual(report['raw']['components'], 2)
        self.assertEqual(report['candidate']['components'], 1)
        self.assertEqual(raw_path.read_bytes(), (self.output / 'thyroid.stl').read_bytes())

    def test_removed_taubin_is_rejected_before_writing(self):
        with self.assertRaisesRegex(TypeError, 'smooth_iterations'):
            export_masks(self.run_dir, {}, 'synthetic', self.output, smooth_iterations=1)
        self.assertFalse(self.output.exists())


if __name__ == '__main__':
    unittest.main()
