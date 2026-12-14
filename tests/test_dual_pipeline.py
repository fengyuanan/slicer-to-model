import argparse
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from itertools import product
from pathlib import Path

import tempfile
from unittest.mock import patch

import numpy as np
import pyvista as pv
import SimpleITK as sitk

from core.io import digest, write_image, write_json
from core.mesh import field_mesh
from core.sdf import query_sdf, signed_distance
from core.spatial import world_points
from ct.__main__ import build_parser
from ct.segmentation import load_cache, mask_stats, phantom, ras_affine, reset_output, segment_case
from ct.comparison import (evaluate_overlap, mesh_settings, print_overlap, read_reference_mask, read_reference_mesh,
                           reference_paths)
from ct.meshing import smooth_mesh_pair
from ct.pipeline import run_reconstruction
from tests import FileTestCase
from ultrasound.__main__ import main


class DualGeometryTests(FileTestCase):
    def test_rotated_ras_sphere_and_surfaces(self):
        image, masks, _, truth = phantom()
        mask = masks["thyroid_gland"]
        affine = ras_affine(image)
        spacing = image.GetSpacing()[::-1]
        np.testing.assert_allclose(world_points(np.zeros(3), affine), [-52, 31, 22])
        center = np.array(truth["thyroid_center_ras_mm"])
        indices = np.array([(np.array(mask.shape) - 1) / 2, [0, 0, 0], [-1, 0, 0]])
        points = world_points(indices, affine)
        field = signed_distance(mask, spacing)
        np.testing.assert_array_equal(field < 0, mask)
        d, valid = query_sdf(points, field, affine)
        np.testing.assert_array_equal(valid, [True, True, False])
        self.assertTrue(np.isnan(d[-1]))
        self.assertLess(d[0], -9)
        self.assertGreater(d[1], 10)
        voxel_volume = mask.sum() * np.prod(spacing)
        mesh = field_mesh(field, mask, affine)
        self.assertEqual(mesh.n_open_edges, 0)
        self.assertLess(abs(mesh.volume / voxel_volume - 1), 0.04)
        np.testing.assert_allclose(mesh.center, center, atol=0.6)

        # 再沿 LPS 的 X 轴倾斜，检查致密网格在真实三维旋转下的物理位置。
        theta = np.deg2rad(23)
        c, s = np.cos(theta), np.sin(theta)
        tilt = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
        image.SetDirection(tuple((tilt @ np.reshape(image.GetDirection(), (3, 3))).ravel()))
        tilted_center = world_points(indices[0], ras_affine(image))
        _, dense_mesh, truncated = smooth_mesh_pair(mask, image, 0, interp_spacing_mm=0.5)
        self.assertFalse(truncated)
        self.assertEqual(dense_mesh.n_open_edges, 0)
        non_manifold = dense_mesh.extract_feature_edges(boundary_edges=False, feature_edges=False,
                                                        manifold_edges=False, non_manifold_edges=True)
        self.assertEqual(non_manifold.n_cells, 0)
        np.testing.assert_allclose(dense_mesh.center, tilted_center, atol=0.05)
        radius = truth["thyroid_radius_mm"]
        median_radius = np.median(np.linalg.norm(dense_mesh.points - tilted_center, axis=1))
        self.assertLess(abs(median_radius - radius), 0.25)
        self.assertLess(abs(dense_mesh.volume / (4 * np.pi * radius ** 3 / 3) - 1), 0.04)

    def test_anisotropic_interpolation_reduces_axial_terraces(self):
        z, y, x = np.ogrid[:13, :65, :67]
        mask = (4 * z - 24) ** 2 + (y - 32) ** 2 + (x - 33) ** 2 <= 15 ** 2
        image = sitk.GetImageFromArray(mask.astype(np.uint8))
        image.SetSpacing((1, 1, 4))
        _, native, _ = smooth_mesh_pair(mask, image, 0.8, interp_spacing_mm=0)
        _, after, _ = smooth_mesh_pair(mask, image, 0.8, interp_spacing_mm=0.5)

        def terrace_fraction(mesh):
            triangles = mesh.points[mesh.regular_faces]
            areas = np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]), axis=1)
            # 原 CT 层间中面上的平行三角形是层阶面积的指标。
            midlayer = np.isclose(np.mod(triangles[:, 0, 2], 4), 2, atol=1e-5)
            flat = np.ptp(triangles[:, :, 2], axis=1) < 1e-5
            return areas[flat & midlayer].sum() / areas.sum()

        # 用同一个毫米级高斯参数，比较在原网格和加密网格上平滑的效果。
        self.assertEqual((native.n_open_edges, after.n_open_edges), (0, 0))
        self.assertGreater(after.n_cells, native.n_cells)
        self.assertGreater(np.unique(np.round(after.points[:, 2], 4)).size,
                           np.unique(np.round(native.points[:, 2], 4)).size)
        native_terrace = terrace_fraction(native)
        self.assertGreater(native_terrace, 0.005)
        self.assertLess(terrace_fraction(after), 0.5 * native_terrace)

    def test_skipping_before_mesh_preserves_final_geometry(self):
        image, masks, _, _ = phantom()
        full = masks["thyroid_gland"]
        for mask in (full, full[:, :, :full.shape[2] // 2]):
            for sigma, spacing in ((0, 0), (0.8, 0.5)):
                with self.subTest(truncated=mask.shape != full.shape, sigma=sigma):
                    _, expected, truncated = smooth_mesh_pair(mask, image, sigma, spacing)
                    before, actual, actual_truncated = smooth_mesh_pair(
                        mask, image, sigma, spacing, include_before=False)
                    self.assertIsNone(before)
                    self.assertEqual(actual_truncated, truncated)
                    np.testing.assert_array_equal(actual.points, expected.points)
                    np.testing.assert_array_equal(actual.faces, expected.faces)

    def test_interpolation_and_smoothing_can_be_disabled(self):
        self.assertEqual(mesh_settings({})["interp_spacing_mm"], 0.5)
        self.assertEqual(mesh_settings({"interp_spacing_mm": None})["interp_spacing_mm"], 0)
        settings = mesh_settings({"interp_spacing_mm": 0.5}, interp_spacing_mm=0, smooth_sigma_mm=0)
        self.assertEqual((settings["interp_spacing_mm"], settings["smooth_sigma_mm"]), (0, 0))
        with self.assertRaisesRegex(ValueError, "interp_spacing_mm"):
            mesh_settings({}, interp_spacing_mm=float("inf"))

    def test_truncated_sdf_does_not_make_up_clearance(self):
        mask = np.zeros((13, 13, 13), dtype=bool)
        mask[:5, 4:9, 4:9] = True
        identity = np.eye(4)
        self.assertIsNone(signed_distance(np.zeros_like(mask), (1, 1, 1)))
        self.assertIsNone(signed_distance(np.ones_like(mask), (1, 1, 1)))
        self.assertEqual(mask_stats(mask, identity)["status"], "truncated")
        field = signed_distance(mask, (1, 1, 1))
        d, valid = query_sdf([[6, 6, 0], [8, 6, 3], [8.25, 6, 3]], field, identity, truncated=True)
        np.testing.assert_array_equal(valid, [False, True, True])
        np.testing.assert_allclose(d[1:], [-1, -.5])
        mesh = field_mesh(field, mask, identity)
        self.assertGreater(mesh.n_open_edges, 0)

    def test_final_models_replace_old_results_and_match_console_overlap(self):
        case = self.root / "unit"
        segment_args = build_parser().parse_args(["--mode", "segment", "--synthetic"])
        common = segment_case(case, segment_args, {})
        self.assertEqual({path.name for path in common.iterdir()}, {"manifest.json", "masks"})
        _, manifest, image = load_cache(case)
        args = build_parser().parse_args(["--mode", "sdf", "--self-check"])
        with redirect_stdout(StringIO()) as console:
            output = run_reconstruction(case, args, mesh_settings({}))
        expected = {f"{organ}.stl" for organ in manifest["masks"]} | {"manifest.json", "masks"}
        self.assertEqual({path.name for path in case.iterdir()}, {"interp", "ct.nii.gz"})
        self.assertEqual({path.name for path in output.iterdir()}, expected)
        after = pv.read(output / "thyroid_gland.stl")
        label = sitk.ReadImage(str(output / "masks/thyroid_gland.nii.gz"))
        scores = evaluate_overlap(after, label, 0.5, 1)
        line = next(line for line in console.getvalue().splitlines() if line.startswith("thyroid_gland"))
        self.assertIn(f"{scores['overlap_rate']:.2%}", line)
        self.assertIn("重建保真度", line)
        mask_hash = digest(output / "masks/thyroid_gland.nii.gz")
        (output / "old.txt").touch()
        (output / "predictions").mkdir()
        (case / "totalseg").mkdir()
        (case / "totalseg/keep.txt").write_text("sibling", encoding="utf-8")
        self.assertEqual(run_reconstruction(case, args, mesh_settings({})), output)
        self.assertEqual({path.name for path in output.iterdir()}, expected)
        self.assertEqual(digest(output / "masks/thyroid_gland.nii.gz"), mask_hash)
        self.assertEqual((case / "totalseg/keep.txt").read_text(encoding="utf-8"), "sibling")

    def test_segment_overwrites_branch_and_missing_hint(self):
        args = argparse.Namespace(input=None, lesion_mask=None, synthetic=True)
        case = self.root / "unit"
        with self.assertRaisesRegex(ValueError, r"--mode segment"):
            load_cache(case)
        first = segment_case(case, args, {})
        (first / "old.stl").touch()
        self.assertEqual(segment_case(case, args, {}), first)
        self.assertFalse((first / "old.stl").exists())
        _, manifest, image = load_cache(case)
        self.assertEqual(manifest["masks"]["lesion_synthetic"]["source"], "synthetic_ellipsoid")
        np.testing.assert_allclose(ras_affine(image), manifest["affine_xyz_to_ras_mm"], atol=1e-5)

    def test_compare_is_read_only_and_external_reference_takes_priority(self):
        root = self.root
        case = root / "unit"
        output = segment_case(case, build_parser().parse_args(["--mode", "segment", "--synthetic"]), {})
        refs = root / "refs"
        refs.mkdir()
        image, masks, _, _ = phantom()
        thyroid = masks["thyroid_gland"]
        reference = np.zeros_like(thyroid, dtype=np.uint8)
        reference.flat[np.flatnonzero(thyroid)[:3]] = 1
        reference.flat[np.flatnonzero(~thyroid)[0]] = 1
        write_image(refs / "thyroid_gland.nii.gz", reference, image)
        write_image(refs / "esophagus.nii.gz", np.zeros_like(reference), image)
        before = {p.relative_to(case): (p.stat().st_mtime_ns, digest(p)) for p in case.rglob("*") if p.is_file()}
        args = build_parser().parse_args(["--mode", "compare", "--slicer-reference-dir", str(refs)])
        with redirect_stdout(StringIO()) as console:
            self.assertEqual(run_reconstruction(case, args, mesh_settings({})), output)
        after = {p.relative_to(case): (p.stat().st_mtime_ns, digest(p)) for p in case.rglob("*") if p.is_file()}
        self.assertEqual(before, after)
        text = console.getvalue()
        thyroid_row = next(line for line in text.splitlines() if line.startswith("thyroid_gland"))
        self.assertIn("75.00%", thyroid_row)
        self.assertIn("原始 CT 网格", text)
        self.assertIn("基准掩膜没有前景", text)
        self.assertIn("缺少该器官", text)
        self.assertIn("missing_reference", text)
        self.assertNotIn("重建保真度", text)
        # 原始 CT 网格比较同样提供体积指标，表面距离不适用。
        cells = thyroid_row.split()
        self.assertEqual(cells[3], f"{3 / thyroid.sum():.2%}")
        self.assertEqual(cells[4], f"{6 / (thyroid.sum() + 4):.2%}")
        self.assertEqual(cells[5], f"{(thyroid.sum() - 4) / 4:+.2%}")
        self.assertEqual(cells[6:8], ["-", "-"])

    def test_compare_requires_external_slicer_reference_before_loading_cache(self):
        argv = ["ultrasound", "ct", "--mode", "compare", "--case-id", "unit", "--output", str(self.root)]
        with patch("sys.argv", argv), patch("ct.pipeline.load_cache") as cache, \
                redirect_stderr(StringIO()) as error, self.assertRaises(SystemExit) as result:
            main()
        self.assertEqual(result.exception.code, 1)
        self.assertIn("--slicer-reference-dir", error.getvalue())
        self.assertIn("外部 3D Slicer", error.getvalue())
        cache.assert_not_called()

    def test_slicer_config_and_cli_precedence(self):
        root = self.root
        config_path = root / "config.json"
        write_json(config_path, {"slicer_reference_dir": "configured_refs", "slicer_coord_system": "lps"})
        argv = ["ultrasound", "ct", "--mode", "compare", "--case-id", "unit", "--config", str(config_path)]
        cases = [([], Path("configured_refs"), "lps"),
                 (["--slicer-reference-dir", "cli_refs"], Path("cli_refs"), "lps"),
                 (["--slicer-coord-system", "ras"], Path("configured_refs"), "ras"),
                 (["--slicer-reference-dir", "cli_refs", "--slicer-coord-system", "ras"], Path("cli_refs"), "ras")]
        for extra, directory, coord in cases:
            with self.subTest(extra=extra), patch("sys.argv", argv + extra), \
                    patch("ct.__main__.run_reconstruction", return_value=root) as run:
                main()
            args = run.call_args.args[1]
            self.assertEqual(args.slicer_reference_dir, directory)
            self.assertEqual(args.slicer_coord_system, coord)
        write_json(config_path, {"slicer_coord_system": "invalid"})
        with patch("sys.argv", argv), redirect_stderr(StringIO()) as error, self.assertRaises(SystemExit):
            main()
        self.assertIn("slicer_coord_system 必须是 ras 或 lps", error.getvalue())

    def test_reconstruction_uses_external_mesh_and_marks_missing_references(self):
        root = self.root
        case = root / "unit"
        segment_case(case, build_parser().parse_args(["--mode", "segment", "--synthetic"]), {})
        refs = root / "refs"
        refs.mkdir()
        image, masks, _, _ = phantom()
        thyroid = masks["thyroid_gland"]
        mesh = field_mesh(signed_distance(thyroid, image.GetSpacing()[::-1]), thyroid, ras_affine(image))
        mesh.save(refs / "thyroid_gland.nii.gz.stl")
        args = build_parser().parse_args(["--mode", "sdf", "--slicer-reference-dir", str(refs), "--self-check"])
        with redirect_stdout(StringIO()) as console:
            run_reconstruction(case, args, mesh_settings({}))
        text = console.getvalue()
        self.assertIn("外部Slicer网格", text)
        self.assertIn("3D Slicer 参考体积", text)
        esophagus = next(line for line in text.splitlines() if line.startswith("esophagus"))
        self.assertIn("missing_reference", esophagus)
        self.assertIn("N/A", esophagus)
        self.assertNotIn("同源输入掩膜", text)
        self.assertNotIn("重建保真度", text)

    def test_output_cleanup_rejects_input_root_and_parent(self):
        root = self.root
        inputs = root / "inputs"
        inputs.mkdir()
        marker = inputs / "keep.txt"
        marker.touch()
        for stage, protected in ((".", ()), ("..", ()), ("inputs", (inputs,))):
            with self.subTest(stage=stage), self.assertRaises(ValueError):
                reset_output(root, stage, protected=protected)
        self.assertTrue(marker.exists())
        workspace = Path(__file__).resolve().parents[1]
        with self.assertRaises(ValueError):
            reset_output(workspace, "data")

    def test_new_cli_runs_interpolation_with_spacing_override(self):
        argv = ["ultrasound", "ct", "--mode", "interp", "--synthetic", "--case-id", "unit", "--output", str(self.root),
                "--interp-spacing-mm", "0", "--smooth-sigma-mm", "0"]
        with patch("sys.argv", argv), patch("ct.comparison.evaluate_overlap") as evaluate, \
                redirect_stdout(StringIO()) as console:
            main()
        self.assertTrue((self.root / "unit/interp/thyroid_gland.stl").is_file())
        self.assertEqual(console.getvalue().strip(), f"STL（RAS+ mm） {self.root / 'unit/interp'}")
        self.assertNotIn("Overlap Rate", console.getvalue())
        self.assertNotIn("同源输入掩膜", console.getvalue())
        evaluate.assert_not_called()
        argv = ["ultrasound", "ct", "--mode", "sdf", "--case-id", "unit", "--output", str(self.root), "--self-check",
                "--interp-spacing-mm", "0", "--smooth-sigma-mm", "0"]
        with patch("sys.argv", argv), redirect_stdout(StringIO()) as console:
            main()
        self.assertIn("Overlap Rate", console.getvalue())
        self.assertIn("同源输入掩膜", console.getvalue())
        self.assertIn("重建保真度", console.getvalue())

    def test_automatic_segmentation_cleans_temporary_predictions(self):
        root = self.root
        image, masks, _, _ = phantom()
        ct = root / "input.nii.gz"
        sitk.WriteImage(image, str(ct))
        args = build_parser().parse_args(["--mode", "totalseg", "--input", str(ct), "--device", "cpu", "--fast"])
        installed = {"classes": list(masks), "version": "test", "cuda_available": False}

        def fake_predict(python, common, model, raw):
            self.assertTrue(model["fast"])
            for organ, mask in masks.items():
                write_image(raw / f"{organ}.nii.gz", mask.astype(np.uint8), image)
            return raw

        case = root / "unit"
        argv = ["ultrasound", "ct", "--mode", "totalseg", "--input", str(ct), "--device", "cpu", "--fast",
                "--output", str(self.root), "--case-id", "unit"]
        with patch("ct.segmentation.model_info", return_value=installed.copy()), \
                patch("ct.segmentation.predict", fake_predict), patch("sys.argv", argv), \
                redirect_stdout(StringIO()) as console:
            main()
        self.assertEqual(console.getvalue().strip(), f"STL（RAS+ mm） {case / 'totalseg'}")
        self.assertNotIn("Overlap Rate", console.getvalue())
        output = case / "totalseg"
        self.assertEqual({p.name for p in output.iterdir()},
                         {"masks", "manifest.json"} | {f"{organ}.stl" for organ in masks})
        self.assertEqual(digest(ct), digest(case / "ct.nii.gz"))
        # 失败时同样释放预测临时目录，不能留下半份 predictions。
        with patch("ct.segmentation.model_info", return_value=installed.copy()), \
                patch("ct.segmentation.predict", side_effect=RuntimeError("prediction failed")):
            with self.assertRaisesRegex(RuntimeError, "prediction failed"):
                segment_case(case, args, {})
        self.assertEqual({p.name for p in output.iterdir()}, {"masks"})

    def test_different_ct_cannot_mix_with_other_branch(self):
        case = self.root / "unit"
        other = case / "totalseg"
        other.mkdir(parents=True)
        write_json(other / "manifest.json", {"request": {"input_sha256": "different"}})
        args = build_parser().parse_args(["--mode", "segment", "--synthetic"])
        with self.assertRaisesRegex(ValueError, "不同 CT"):
            segment_case(case, args, {})
        self.assertFalse((case / "interp").exists())

    def test_cli_rejects_unsupported_mode(self):
        with redirect_stderr(StringIO()) as error, self.assertRaises(SystemExit) as result:
            build_parser().parse_args(["--mode", "mesh"])
        self.assertEqual(result.exception.code, 2)
        self.assertIn("invalid choice: 'mesh'", error.getvalue())


class SlicerOverlapTests(FileTestCase):
    def setUp(self):
        super().setUp()
        self.organ = "thyroid_gland"
        self.radius = 5.0
        self.sphere = pv.Sphere(radius=self.radius, center=(10.13, 15.21, 3.32), theta_resolution=90, phi_resolution=90)

    def test_identical_meshes_and_analytic_voxel_volume(self):
        scores = evaluate_overlap(self.sphere, self.sphere.copy(), 0.25, 1)
        self.assertEqual(scores["status"], "ok")
        self.assertGreater(scores["dice"], 0.99)
        self.assertGreater(scores["iou"], 0.98)
        self.assertGreater(scores["overlap_rate"], 0.99)
        self.assertLess(scores["surface_mean_mm"], 1e-3)
        exact_volume = 4 * np.pi * self.radius ** 3 / 3
        self.assertLess(abs(scores["volume_model_mm3"] / exact_volume - 1), 0.02)

    def test_shifted_sphere_matches_analytic_overlap_and_surface_distances(self):
        shift = 2.0
        other = self.sphere.translate((shift, 0, 0))
        scores = evaluate_overlap(self.sphere, other, 0.25, 1)
        r = self.radius
        intersection = np.pi * (4 * r + shift) * (2 * r - shift) ** 2 / 12
        volume = 4 * np.pi * r ** 3 / 3
        self.assertAlmostEqual(scores["dice"], intersection / volume, delta=0.02)
        self.assertAlmostEqual(scores["iou"], intersection / (2 * volume - intersection), delta=0.02)
        self.assertAlmostEqual(scores["overlap_rate"], intersection / volume, delta=0.02)
        self.assertAlmostEqual(scores["precision"], intersection / volume, delta=0.02)
        # 等半径球的绝对表面距离在 [0, shift] 上均匀分布。
        self.assertAlmostEqual(scores["surface_mean_mm"], shift / 2, delta=0.04)
        self.assertAlmostEqual(scores["surface_p95_mm"], 0.95 * shift, delta=0.04)
        self.assertAlmostEqual(scores["surface_max_mm"], shift, delta=0.04)
        self.assertAlmostEqual(scores["surface_overlap_at_tol"], 1 / shift, delta=0.03)

    def test_lps_mesh_conversion_and_disjoint_bounds(self):
        directory = self.root
        lps = self.sphere.copy()
        lps.points *= [-1, -1, 1]
        lps.save(directory / f"{self.organ}.ply")
        for coord, expected in (("lps", 1), ("ras", 0)):
            with self.subTest(coord=coord):
                args = build_parser().parse_args(["--mode", "compare", "--slicer-reference-dir", str(self.root),
                                                 "--slicer-coord-system", coord])
                _, path = reference_paths(args.slicer_reference_dir, [self.organ])[self.organ]
                reference = read_reference_mesh(path, args.slicer_coord_system)
                scores = evaluate_overlap(self.sphere, reference, 0.5, 1)
                self.assertAlmostEqual(scores["dice"], expected, delta=0.001)
                self.assertEqual(scores["disjoint_bounds"], coord == "ras")

    def test_nifti_reference_compares_with_shifted_b0(self):
        image, masks, _, _ = phantom()
        mask = masks[self.organ]
        mesh = field_mesh(signed_distance(mask, image.GetSpacing()[::-1]), mask, ras_affine(image))
        shifted = mesh.translate((2, 0, 0))
        directory = self.root
        path = directory / f"{self.organ}.nii.gz"
        write_image(path, mask.astype(np.uint8), image)
        label = read_reference_mask(path, image)
        row = evaluate_overlap(shifted, label, 0.5, 1)
        self.assertEqual(row["status"], "ok")
        self.assertTrue(0.80 < row["dice"] < 0.95)
        self.assertAlmostEqual(row["iou"], row["dice"] / (2 - row["dice"]))
        self.assertAlmostEqual(row["overlap_rate"], row["intersection_volume_mm3"] / row["volume_reference_mm3"])
        self.assertGreater(row["assd_mm"], 0.5)
        self.assertGreater(row["hd95_mm"], row["assd_mm"])

    def test_open_surface_keeps_surface_metrics_only(self):
        open_mesh = pv.Plane(center=self.sphere.center).triangulate()
        row = evaluate_overlap(open_mesh, self.sphere, 0.5, 1)
        self.assertEqual(row["status"], "open_surface_skipped")
        self.assertNotIn("dice", row)
        self.assertNotIn("volume_model_mm3", row)
        self.assertGreater(row["surface_mean_mm"], 0)
        self.assertEqual(row["surface_overlap_at_tol"], 0)

    def test_reference_mask_grid_and_label_validation(self):
        ct = sitk.Image((5, 5, 5), sitk.sitkUInt8)
        array = np.zeros((5, 5, 5), dtype=np.uint8)
        array[1:3, 1:3, 1:3] = 7
        directory = self.root
        vector_path = directory / f"{self.organ}.seg.nrrd"
        vector = sitk.GetImageFromArray(np.stack((array, np.zeros_like(array)), axis=-1), isVector=True)
        vector.SetMetaData("Segment0_ID", "one")
        sitk.WriteImage(vector, str(vector_path))
        normalized = read_reference_mask(vector_path, ct)
        np.testing.assert_array_equal(sitk.GetArrayFromImage(normalized), array > 0)
        vector.SetMetaData("Segment1_ID", "two")
        sitk.WriteImage(vector, str(vector_path))
        with self.assertRaisesRegex(ValueError, "单器官二值掩膜"):
            read_reference_mask(vector_path, ct)
        mask_path = directory / f"{self.organ}.nii"
        array[3, 3, 3] = 2
        write_image(mask_path, array, ct)
        with self.assertRaisesRegex(ValueError, "单器官二值掩膜"):
            read_reference_mask(mask_path, ct)
        shifted_ct = sitk.Image(ct)
        shifted_ct.SetOrigin((1, 0, 0))
        write_image(mask_path, array, shifted_ct)
        with self.assertRaisesRegex(ValueError, "Origin 与缓存 CT 不一致"):
            read_reference_mask(mask_path, ct)

    def test_reference_matching_requires_exactly_one_file_per_matched_organ(self):
        directory = self.root
        with self.assertRaisesRegex(ValueError, "不存在"):
            reference_paths(directory / "missing", [self.organ])
        with self.assertRaisesRegex(ValueError, "没有匹配"):
            reference_paths(directory, [self.organ])
        (directory / f"{self.organ}.obj").touch()
        (directory / f"{self.organ}.nrrd").touch()
        with self.assertRaisesRegex(ValueError, "有多个"):
            reference_paths(directory, [self.organ])

    def test_slicer_export_names_and_unrelated_files(self):
        for source_suffix, mesh_suffix in product((".nii.gz", ".nii"), (".stl", ".ply", ".vtk", ".obj")):
            with self.subTest(source_suffix=source_suffix, mesh_suffix=mesh_suffix), \
                    tempfile.TemporaryDirectory() as folder:
                directory = Path(folder)
                (directory / "ct.nii.gz").touch()
                (directory / "source.json").touch()
                (directory / "masks").mkdir()
                (directory / "masks/thyroid_gland.nii.gz").touch()
                path = directory / f"{self.organ}{source_suffix}{mesh_suffix}"
                path.touch()
                self.assertEqual(reference_paths(directory, [self.organ, "esophagus"]),
                                 {self.organ: ("mesh", path)})
                (directory / f"{self.organ}.stl").touch()
                with self.assertRaisesRegex(ValueError, "有多个"):
                    reference_paths(directory, [self.organ])

    def test_console_reports_optimization_metrics_and_unavailable_values(self):
        scores = {"status": "ok", "overlap_rate": 0.9424, "precision": 0.9851, "dice": 0.9633,
                  "volume_diff_fraction": -0.0432, "assd_mm": 0.312, "hd95_mm": 0.987}
        rows = [(self.organ, "外部Slicer网格", scores),
                ("expanded", "外部Slicer网格", {**scores, "volume_diff_fraction": 0.0432}),
                ("missing", "外部Slicer参考", {"status": "missing_reference", "note": "缺少该器官的 Slicer 参考。"}),
                ("open", "外部Slicer网格", {"status": "open_surface_skipped", "assd_mm": 0.5,
                                        "hd95_mm": 1.2, "surface_overlap_at_tol": 0.8})]
        with redirect_stdout(StringIO()) as console:
            print_overlap(rows, voxel_mm=0.5, surface_tol_mm=1)
        lines = console.getvalue().splitlines()
        self.assertEqual(lines[0], "Overlap Rate = 交集体积 / 3D Slicer 参考体积（评估步长 0.5 mm）")
        for title in ("Overlap Rate", "Precision", "Dice", "Vol Diff", "ASSD(mm)", "HD95(mm)"):
            self.assertIn(title, lines[1])
        self.assertEqual(lines[2].split()[2:8], ["94.24%", "98.51%", "96.33%", "-4.32%", "0.312", "0.987"])
        self.assertIn("+4.32%", lines[3])
        self.assertEqual(lines[4].split()[2:8], ["N/A", "N/A", "N/A", "N/A", "-", "-"])
        self.assertIn("missing_reference", lines[4])
        self.assertEqual(lines[5].split()[2:8], ["N/A", "N/A", "N/A", "N/A", "0.500", "1.200"])
        self.assertIn("表面重合率（1 mm）=80.00%", lines[5])
