"""All fixtures are synthetic, outside image archives and production scenes."""

import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1] / "skills" / "reference-to-3d" / "scripts"
sys.path.insert(0, str(HERE))
try:
    import cv2 as cv
except ImportError:
    raise unittest.SkipTest("Optional OpenCV integration") from None
import vision_check as check  # noqa: E402
import vision_pairs as pairs  # noqa: E402
import vision_pose as pose  # noqa: E402


class Probes(unittest.TestCase):
    def test_subpixel_edge_and_illumination(self):
        a = np.full((100, 120, 3), 203, np.uint8)
        a[50:] = 53
        spec = dict(start=[55, 35], end=[55, 65], width=6)

        def at(im):
            return check.strip(im, spec)[0]["fall_px"]

        g = cv.GaussianBlur(a, (0, 0), 1.1)
        self.assertAlmostEqual(at(g), 14.5, delta=0.25)
        self.assertAlmostEqual(at(cv.convertScaleAbs(g, alpha=0.7, beta=34)), at(g), delta=0.25)
        for d in [-5.0, -1.5, 0.75, 4.0]:
            m = cv.warpAffine(g, np.float32([[1, 0, 0], [0, 1, d]]), (120, 100))
            self.assertAlmostEqual(at(m) - at(g), d, delta=0.25)
        self.assertIsNone(at(np.full_like(g, 140)))
        with self.assertRaises(ValueError):
            check.strip(g, dict(spec, start=[-2, -1]))

    def test_two_edges_are_ambiguous(self):
        im = np.full((90, 60, 3), 220, np.uint8)
        im[27:39] = 35
        im[52:64] = 35
        a, _ = check.strip(im, dict(start=[30, 17], end=[30, 69], width=6))
        self.assertIsNone(a["fall_px"])
        self.assertIn("competing_falling_edges", a["reasons"])

    def test_blob_centres_in_full_image_with_nonzero_origin(self):
        im = np.full((100, 180, 3), 222, np.uint8)
        points = [(92, 53), (115, 69), (139, 33)]
        for centre in points:
            cv.circle(im, centre, 5, (20, 20, 20), -1, cv.LINE_AA)
        cv.circle(im, (21, 46), 5, (20, 20, 20), -1, cv.LINE_AA)
        p = dict(roi=[73, 16, 92, 74], area_px=[40, 140], min_dist_px=6, polarity="dark")
        raw = im.copy()
        r, _ = check.blobs(im, p)
        self.assertEqual(r["status"], "proposals_only")
        np.testing.assert_allclose(sorted(r["centres"]), points, atol=0.18)
        np.testing.assert_array_equal(im, raw)
        inv, _ = check.blobs(255 - im, dict(p, polarity="bright"))
        np.testing.assert_allclose(sorted(inv["centres"]), points, atol=0.18)
        self.assertEqual(check.blobs(np.zeros_like(im), p)[0]["status"], "no_candidates")
        with self.assertRaises(ValueError):
            check.blobs(im, dict(p, roi=[0, -5, 120, 120]))

    def test_colour_wraparound_and_empty(self):
        hsv = np.full((70, 80, 3), (40, 241, 218), np.uint8)
        hsv[10:30, 33:41, 0] = 4
        hsv[30:49, 33:41, 0] = 176
        hsv[55, 2, 0] = 0
        p = dict(
            roi=[0, 0, 80, 70],
            min_area=5,
            ranges=[[[0, 70, 40], [9, 255, 255]], [[171, 70, 40], [179, 255, 255]]],
        )
        read, mask = check.hsv(cv.cvtColor(hsv, cv.COLOR_HSV2BGR), p)
        self.assertEqual(read["components"], 1)
        np.testing.assert_allclose(read["centre"], [36.5, 29])
        self.assertEqual(read["foreground_px"], 39 * 8)
        self.assertAlmostEqual(read["major_axis_from_vertical_deg"], 0, delta=0.1)
        blank, _ = check.hsv(np.zeros_like(hsv), p)
        self.assertIsNone(blank["major_axis_from_vertical_deg"])
        self.assertEqual(blank["foreground_px"], 0)
        for invalid in [dict(p, roi=[-1, 0, 10, 10]), dict(p, ranges=[[[2, 0, 0], [180, 255, 255]]])]:
            with self.assertRaises(ValueError):
                check.hsv(hsv, invalid)

    def test_period_and_partial_ring(self):
        def disc(n):
            z = np.full((200, 200, 3), 220, np.uint8)
            for r, col in [(76, 80), (72, 192), (39, 45), (29, 165)]:
                cv.circle(z, (100, 100), r, (col,) * 3, -1, cv.LINE_AA)
            for j in range(n):
                a = 2 * math.pi * j / n
                q = (round(100 + 57 * math.cos(a)), round(100 + 57 * math.sin(a)))
                cv.circle(z, q, 5, (32,) * 3, -1, cv.LINE_AA)
            return cv.GaussianBlur(z, (0, 0), 0.8)

        t = np.arange(16) * 2 * math.pi / 16
        spec = dict(outline=100.0 + 76 * np.c_[np.cos(t), np.sin(t)], cycles=[7, 32], complete=True)
        for n in (18, 21, 24):
            self.assertEqual(check.ring(disc(n), spec)[0]["periods"], n)
        self.assertIsNone(check.ring(disc(21), dict(spec, complete=False))[0]["periods"])
        self.assertIsNone(check.ring(np.zeros((200, 200, 3), np.uint8), spec)[0]["periods"])
        dots = dict(spec, spots=dict(polarity="dark", thresholds=[65, 96, 134], area_px=[25, 140]))
        complete = disc(21)
        self.assertEqual(check.ring(complete, dots)[0]["spots"]["visible_spots"], 21)
        cv.circle(complete, (157, 100), 9, (192,) * 3, -1)
        missing, _ = check.ring(complete, dots)
        self.assertEqual(missing["periods"], 21)
        self.assertEqual(missing["spots"]["visible_spots"], 20)
        self.assertEqual(missing["spots"]["status"], "period_count_conflict")
        with self.assertRaises(ValueError):
            check.ring(disc(21), dict(spec, outline=spec["outline"][:8]))


class PairTests(unittest.TestCase):
    def test_epipolar_rejection(self):
        v = dict(
            eye=[0, 0, 10],
            right=[1, 0, 0],
            up=[0, 1, 0],
            near=[0, 0, 1],
            center_px=[200, 200],
            focal_px=300,
        )
        w = dict(v, eye=[1, 0, 10])
        x = np.array([[200, 205], [160, 220], [188, 137]], float)
        y = x - [30.0, 0.0]
        y[1, 1] += 7
        y[2, 0] += 110
        d = pairs.epipolar_error([v, w], x, y)
        # A wrong correspondence along an epipolar line passes this test alone.
        np.testing.assert_allclose(d, [0, 7, 0], atol=1e-5)
        with self.assertRaises(ValueError):
            pairs.epipolar_error([v, v], x, y)

    def test_blank_and_texture(self):
        x = np.zeros((320, 400, 3), np.uint8)
        a = pairs.extract(x)
        self.assertEqual(pairs.propose(a, a), [])
        rng = np.random.default_rng(165)
        for cx, cy in rng.integers([8, 8], [380, 290], (280, 2)):
            col = tuple(map(int, rng.integers(35, 255, 3)))
            cv.circle(x, (cx, cy), int(rng.integers(2, 8)), col, -1)
        y = cv.warpAffine(x, np.float32([[1, 0, 8], [0, 1, 5]]), (400, 320))
        a, b = pairs.extract(x), pairs.extract(y)
        m = pairs.propose(a, b)
        self.assertGreater(len(m), 30)
        actual = np.array([b[0][j] - a[0][i] for i, j, _ in m])
        np.testing.assert_allclose(np.median(actual, axis=0), [8, 5], atol=0.2)


class PoseTests(unittest.TestCase):
    def test_camera_vs_part(self):
        v = dict(
            eye=[0, 0, 10],
            right=[1, 0, 0],
            up=[0, 1, 0],
            near=[0, 0, 1],
            center_px=[200, 200],
            focal_px=300,
        )
        rng = np.random.default_rng(85)
        points = rng.uniform(-2, 2, (60, 3))
        uv = 200.0 + 300.0 * points[:, :2] * [1, -1] / (10 - points[:, 2, None])
        fit = np.arange(len(uv)) < 35
        moved = uv.copy()
        moved[-2:] += [-5.0, 3.0]
        q = pose.pose_only(v, points, moved, fit)
        np.testing.assert_allclose(q["trial"], uv, atol=1.0e-4)
        camera = 200.0 + 300.0 * (points[:, :2] + [0.3, 0.12]) * [1, -1] / (10 - points[:, 2, None])
        q = pose.pose_only(v, points, camera, fit)
        np.testing.assert_allclose(q["trial"], camera, atol=1.0e-4)
        np.testing.assert_allclose(q["locked"], uv, atol=1.0e-4)
        with self.assertRaises(ValueError):
            pose.pose_only(v, points, uv, np.arange(len(uv)) < 5)
        with self.assertRaises(ValueError):
            pose.inspect(
                dict(holdout=["b"]), dict(view="b", fit=["a"], check=["a"], target=["k"], near=["n"])
            )

    def test_holdout_input_and_coordinate_convention(self):
        v = dict(
            eye=[0, 0, 10],
            right=[1, 0, 0],
            up=[0, 1, 0],
            near=[0, 0, 1],
            center_px=[200, 200],
            focal_px=300,
        )
        rng = np.random.default_rng(170)
        X = rng.uniform(-2, 2, (40, 3))
        locked = 200 + 300 * X[:, :2] * [1, -1] / (10 - X[:, 2, None])
        moved = locked.copy()
        moved[-1] += [2, 3]
        ids = [f"p{i}" for i in range(len(X))]

        def record(i):
            return dict(
                xyz=X[i].tolist(),
                observations=dict(
                    b=dict(
                        split="holdout",
                        predicted_px=locked[i].tolist(),
                        error_px=float(np.linalg.norm(moved[i] - locked[i])),
                    )
                ),
            )

        src = dict(views=dict(b=v), points={k: record(i) for i, k in enumerate(ids)}, holdout=["b"])
        split = dict(
            view="b",
            fit=ids[:21],
            check=ids[21:35],
            near=ids[35:-1],
            target=ids[-1:],
            observed={k: moved[i].tolist() for i, k in enumerate(ids)},
        )
        r = pose.inspect(src, split)
        self.assertEqual(len(r["inliers"]), 21)
        self.assertEqual(r["held_groups_with_regression"], [])
        self.assertAlmostEqual(r["groups"]["target"]["trial"]["median_px"], math.sqrt(13), places=4)
        with self.assertRaises(ValueError):
            pose.inspect(dict(src, holdout=[]), split)
        split["observed"]["p23"][0] += 0.5
        with self.assertRaises(ValueError):
            pose.inspect(src, split)


class CliTests(unittest.TestCase):
    def test_file_roundtrip_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            a = np.full((60, 80, 3), 115, np.uint8)
            a[5:20, 24:35] = [0, 0, 230]
            job = dict(
                images=[],
                probes=[
                    dict(
                        id="line", type="hsv", roi=[1, 1, 60, 40], ranges=[[[0, 70, 80], [5, 255, 255]]]
                    )
                ],
            )
            for i, factor in enumerate((1, 3)):
                path = base / f"对照图{i}.png"
                b = cv.resize(a, None, fx=factor, fy=factor, interpolation=cv.INTER_NEAREST)
                cv.imencode(".png", b)[1].tofile(path)
                job["images"].append(dict(id=f"v{i}", path=path.name, reduction=factor))
            cfg = base / "task.json"
            cfg.write_text(json.dumps(job), encoding="utf8")
            folder = base / "测量"
            proc = subprocess.run(
                [sys.executable, "-B", str(HERE / "vision_check.py"), str(cfg), str(folder)],
                env=dict(os.environ, PYTHONUTF8="1"),
                capture_output=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            result = json.loads((folder / "measurements.json").read_text(encoding="utf8"))
            self.assertEqual(result["probes"][0]["mask_comparisons"]["v1"]["iou"], 1)
            with self.assertRaises(FileExistsError):
                check.inspect(job, base, folder)
            job["images"][1]["reduction"] = 1
            with self.assertRaises(ValueError):
                check.inspect(job, base, base / "other")


if __name__ == "__main__":
    unittest.main()
