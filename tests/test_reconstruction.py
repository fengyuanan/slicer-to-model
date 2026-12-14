import unittest
from contextlib import redirect_stdout
from io import StringIO

import numpy as np
import pyvista as pv
import SimpleITK as sitk
from PIL import Image

from ct.__main__ import build_parser
from ct.meshing import smooth_mesh_pair
from ct.official_masks import read_official_mask
from ct.pipeline import reconstruct, validate_reconstruction
from core.surface_distance import surface_distances
from ct.volume import filter_volume, load_volume, read_dicom, resample_volume, segment
from tests import FileTestCase


def physical_center(image):
    return image.TransformContinuousIndexToPhysicalPoint([(n - 1) / 2 for n in image.GetSize()])


def write_synthetic_dicom(directory, positions, uid, *, shift_x=0, labels=None):
    writer = sitk.ImageFileWriter()
    writer.KeepOriginalImageUIDOn()
    for i, z in enumerate(positions):
        pixels = labels[i] if labels is not None else np.full((8, 9), -1000 + i*100, dtype=np.int16)
        image = sitk.GetImageFromArray(pixels)
        image.SetSpacing((0.8, 1.2))
        tags = {"0008|0008": "ORIGINAL\\PRIMARY\\AXIAL", "0008|0060": "CT",
                "0008|0016": "1.2.840.10008.5.1.4.1.1.2", "0008|0018": f"{uid}.{i+1}",
                "0020|000d": "1.2.826.0.1.3680043.10.543.3", "0020|000e": uid,
                "0020|0052": "1.2.826.0.1.3680043.10.543.4", "0020|0013": str(20-i),
                "0020|0032": f"{10+i*shift_x}\\20\\{z}", "0020|0037": "1\\0\\0\\0\\1\\0",
                "0028|0030": "1.2\\0.8", "0028|1052": "-1024", "0028|1053": "2", "0028|1054": "HU"}
        if labels is not None:
            tags.update({"0028|1052": "0", "0028|1053": "1"})
        for k, v in tags.items():
            image.SetMetaData(k, v)
        writer.SetFileName(str(directory / f"series-{uid.split('.')[-1]}-slice-{20-i}.dcm"))
        writer.Execute(image)


class VolumeTests(FileTestCase):
    def test_zip_input_tells_user_to_import_before_reconstruction(self):
        path = self.root / "data.zip"
        path.touch()
        with self.assertRaisesRegex(ValueError, r"python -m ultrasound ct-import"):
            load_volume(path)

    def test_dicom_series_selection_spatial_order_and_rescale(self):
        p = self.root
        first = "1.2.826.0.1.3680043.10.543.100"
        second = "1.2.826.0.1.3680043.10.543.200"
        write_synthetic_dicom(p, [31, 33.7, 36.4], first)
        write_synthetic_dicom(p, [1, 3], second)
        with self.assertRaisesRegex(ValueError, "多个序列"):
            load_volume(p)
        image, info = load_volume(p, uid=first)
        self.assertEqual(info["intensity_units"], "HU")
        self.assertEqual(image.GetSize(), (9, 8, 3))
        np.testing.assert_allclose(image.GetSpacing(), [0.8, 1.2, 2.7])
        np.testing.assert_allclose(image.GetOrigin(), [10, 20, 31])
        np.testing.assert_array_equal(sitk.GetArrayFromImage(image)[:, 0, 0], [-1000, -900, -800])

    def test_irregular_or_shifted_dicom_is_rejected(self):
        p = self.root
        write_synthetic_dicom(p, [2, 4, 8], "1.2.826.0.1.3680043.10.543.100")
        write_synthetic_dicom(p, [2, 4, 6], "1.2.826.0.1.3680043.10.543.200", shift_x=0.2)
        with self.assertRaisesRegex(ValueError, "层间距不规则"):
            load_volume(p, uid="1.2.826.0.1.3680043.10.543.100")
        with self.assertRaisesRegex(ValueError, "平面内位移"):
            load_volume(p, uid="1.2.826.0.1.3680043.10.543.200")

    def test_official_mask_normalizes_labels_and_requires_original_grid(self):
        ct, labels_dir = (self.root / name for name in ("ct", "labels"))
        ct.mkdir()
        labels_dir.mkdir()
        positions = [31, 33, 35]
        write_synthetic_dicom(ct, positions, "1.2.826.0.1.3680043.10.543.100")
        reader = sitk.ImageSeriesReader()
        reference, _ = read_dicom(ct, None, reader=reader)
        labels = np.zeros((3, 8, 9), dtype=np.int16)
        labels[0, 1, 2] = labels[2, 5, 6] = 255
        uid = "1.2.826.0.1.3680043.10.543.200"
        write_synthetic_dicom(labels_dir, positions, uid, labels=labels)
        mask, info = read_official_mask(labels_dir, reference, reader)
        np.testing.assert_array_equal(mask, labels != 0)
        self.assertEqual(info["foreground_label"], 255)
        labels[1, 2, 3] = 2
        write_synthetic_dicom(labels_dir, positions, uid, labels=labels)
        with self.assertRaisesRegex(ValueError, "0/255 编码"):
            read_official_mask(labels_dir, reference, reader)
        write_synthetic_dicom(labels_dir, [z + 2 for z in positions], uid, labels=labels)
        with self.assertRaisesRegex(ValueError, "三维网格不一致"):
            read_official_mask(labels_dir, reference, reader)

    def test_images_require_order_and_spacing_and_preserve_values(self):
        p = self.root
        Image.fromarray(np.full((5, 7), 999, dtype=np.uint16)).save(p / "slice10.png")
        Image.fromarray(np.full((5, 7), 12, dtype=np.uint8)).save(p / "slice2.jpg")
        with self.assertRaisesRegex(ValueError, "指定"):
            load_volume(p, kind="images", order="natural")
        image, info = load_volume(p, kind="images", spacing=(0.6, 0.7, 3.0), order="natural")
        self.assertEqual(info["intensity_units"], "image_gray_level_not_HU")
        self.assertEqual(image.GetSpacing(), (0.6, 0.7, 3.0))
        np.testing.assert_array_equal(sitk.GetArrayFromImage(image)[:, 0, 0], [12, 999])
        manifest = p / "order.txt"
        manifest.write_text("slice10.png\nslice2.jpg\n", encoding="utf-8")
        explicit, _ = load_volume(p, kind="images", spacing=(1, 1, 1), order_file=manifest)
        np.testing.assert_array_equal(sitk.GetArrayFromImage(explicit)[:, 0, 0], [999, 12])

    def test_resample_preserves_field_center_and_direction(self):
        image = sitk.Image((15, 16, 9), sitk.sitkFloat32) + 37
        image.SetSpacing((0.6, 0.8, 2.1))
        image.SetOrigin((30, 40, 50))
        image.SetDirection((0, -1, 0, 1, 0, 0, 0, 0, 1))
        resized = resample_volume(image, (0.9, 0.9, 0.9), "linear")
        self.assertEqual(resized.GetDirection(), image.GetDirection())
        np.testing.assert_allclose(physical_center(resized), physical_center(image))
        self.assertTrue((np.array(resized.GetSize())*resized.GetSpacing() >= np.array(image.GetSize())*image.GetSpacing() - 1e-9).all())
        np.testing.assert_allclose(sitk.GetArrayFromImage(resized), 37)

    def test_filter_and_morphology_keep_main_component(self):
        voxels = np.zeros((16, 16, 16), dtype=np.float32)
        voxels[5:12, 5:12, 5:12] = 400
        voxels[8, 8, 8] = 0
        voxels[2, 2, 2] = 400
        image = sitk.GetImageFromArray(voxels)
        image.SetSpacing((0.8, 1, 2))
        image.SetOrigin((3, 4, 5))
        for gaussian, median in ((0.75, 0), (0, 1.1)):
            result = filter_volume(image, gaussian, median)
            self.assertEqual(result.GetOrigin(), image.GetOrigin())
            self.assertLess(sitk.GetArrayFromImage(result)[2, 2, 2], 180)
        mask = segment(image, 200, 500, 0, 1.1, 1)
        self.assertTrue(mask[8, 8, 8])
        self.assertFalse(mask[2, 2, 2])


class MeshTests(FileTestCase):
    def test_zero_samples_at_crop_edges_do_not_open_an_interior_surface(self):
        mask = np.zeros((12, 12, 12), dtype=bool)
        mask[3:9, 3:9, 3:9] = True
        image = sitk.GetImageFromArray(mask.astype(np.uint8))
        image.SetSpacing((1, 1, 2))
        before, after, truncated = smooth_mesh_pair(mask, image, 0, interp_spacing_mm=0.5)
        self.assertFalse(truncated)
        self.assertEqual((before.n_open_edges, after.n_open_edges), (0, 0))

    def test_touching_edge_stays_open_after_smoothing_and_axis_reflection(self):
        mask = np.zeros((5, 5, 5), dtype=bool)
        mask[:3, 1:4, 1:4] = True
        image = sitk.GetImageFromArray(mask.astype(np.uint8))
        image.SetSpacing((3, 2, 1.3))
        image.SetOrigin((10, 20, 30))
        image.SetDirection((-1, 0, 0, 0, 1, 0, 0, 0, 1))
        for step in (0, 0.5):
            with self.subTest(interp_spacing_mm=step):
                before, after, truncated = smooth_mesh_pair(mask, image, 0.8, interp_spacing_mm=step)
                self.assertTrue(truncated)
                for mesh in (before, after):
                    self.assertGreater(mesh.n_open_edges, 0)
                    self.assertAlmostEqual(mesh.bounds[4], 30)
                    np.testing.assert_allclose(mesh.center[:2], [-4, -24])

    def test_surface_distance_to_parallel_triangle_interior(self):
        vertices = np.array([[0., 0., 0.], [3., 0., 0.], [0., 5., 0.]])
        faces = [3, 0, 1, 2]
        a = pv.PolyData(vertices, faces)
        b = pv.PolyData(vertices + [0, 0, 2.5], faces)
        stats = surface_distances(a, b)
        self.assertAlmostEqual(stats["surface_mean_mm"], 2.5)
        self.assertAlmostEqual(stats["surface_p95_mm"], 2.5)

    def test_threshold_entry_exports_final_stl(self):
        path = self.root / "ct.nii.gz"
        voxels = np.full((24, 24, 24), -100, dtype=np.float32)
        voxels[5:19, 5:19, 5:19] = 125
        sitk.WriteImage(sitk.GetImageFromArray(voxels), str(path))
        with redirect_stdout(StringIO()) as console:
            output = reconstruct(path, self.root / "out", 100)
        self.assertEqual({path.name for path in output.iterdir()},
                         {"threshold.stl"})
        self.assertRegex(console.getvalue(), r"threshold\s+同源输入掩膜\s+\d+\.\d{2}%")

    def test_output_cannot_be_inside_input_directory(self):
        p = self.root
        output = p / "out"
        args = build_parser().parse_args(["--input", str(p), "--output", str(output), "--threshold", "0"])
        with self.assertRaisesRegex(ValueError, "位置分离"):
            validate_reconstruction(args.input, args.output)
        self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
