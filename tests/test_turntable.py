"""Synthetic multi-view fixtures. The projection here does not import the solver."""
import copy
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

HERE = Path(__file__).resolve().parents[1] / "skills" / "reference-to-3d" / "scripts"
sys.path.insert(0, str(HERE))
import turntable


def fixture():
    angles = [-75, -43, 0, 26, 58, 112, 155, 205, 240]
    views = {f"v{i}": {"azimuth_deg": a, "center_px": [500+i*.3, 370-i*.4]} for i, a in enumerate(angles)}
    truth = np.random.default_rng(11).uniform(-1, 1, (10, 3))
    points = {}
    for j, (x, y, z) in enumerate(truth):
        row = points[f"p{j}"] = {}
        for k, v in views.items():
            a, e = map(math.radians, [v["azimuth_deg"], 11])
            cx, cy = v["center_px"]
            side = x*math.cos(a) + y*math.sin(a)
            forward = x*math.sin(a) - y*math.cos(a)
            up = z*math.cos(e) - forward*math.sin(e)
            d = 9 - (forward*math.cos(e) + z*math.sin(e))
            row[k] = [cx+1630*side/d, cy-1630*up/d]
    spec = {"radius": 9, "focal_px": 1370, "elevation_deg": 3,
            "fit": ["focal_px", "elevation_deg"]}
    return truth, dict(mode="turntable", views=views, orbit=spec, tracks=points, holdout=["v3", "v6"])


class Turntable(unittest.TestCase):
    def test_optics_and_dimension(self):
        xyz, job = fixture()
        job["scale"] = {"pair": ["p1", "p4"], "distance": 75, "unit": "mm"}
        r = turntable.solve(job)
        self.assertAlmostEqual(r["calibration"]["elevation_deg"], 11, places=5)
        self.assertAlmostEqual(r["calibration"]["focal_px"], 1630, places=3)
        self.assertEqual(r["errors"]["holdout"]["count"], 20)
        self.assertLess(r["errors"]["holdout"]["max_px"], 1e-5)
        for i, p in enumerate(xyz):
            np.testing.assert_allclose(r["points"][f"p{i}"]["xyz"], p, atol=1e-6)
        self.assertAlmostEqual(r["scale"]["units_per_coordinate"], 75/np.linalg.norm(xyz[1]-xyz[4]), places=5)

    def test_frame_major_observations_and_scale(self):
        xyz, job = fixture()
        for name, row in job["views"].items():
            row["points"] = {k: v[name] for k, v in job["tracks"].items()}
        with self.assertRaisesRegex(ValueError, "not both"):
            turntable.solve(job)
        job.pop("tracks")
        job["scale"] = {"pair": ["p1", "p4"], "distance": 75, "unit": "mm"}
        job["measure"] = [["p2", "p3"]]
        job["orbit"]["elevation_deg"] = -2
        report = turntable.solve(job)
        self.assertTrue(report["warnings"])
        self.assertNotIn("points", report["views"]["v5"])
        m = report["measurements"][0]
        self.assertEqual(m["unit"], "mm")
        expected = 75*np.linalg.norm(xyz[2]-xyz[3])/np.linalg.norm(xyz[1]-xyz[4])
        self.assertAlmostEqual(m["distance"], expected, places=4)
        job["measure"] = [["p2", "absent"]]
        with self.assertRaisesRegex(ValueError, "Cannot measure"):
            turntable.solve(job)

    def test_holdout_does_not_move_geometry(self):
        xyz, job = fixture()
        a = turntable.solve(job)
        job["tracks"]["p2"]["v3"][0] += 120
        b = turntable.solve(job)
        self.assertEqual(b["views"], a["views"])
        self.assertEqual(b["points"]["p2"]["xyz"], a["points"]["p2"]["xyz"])
        self.assertAlmostEqual(b["errors"]["holdout"]["max_px"], 120, places=4)
        self.assertEqual(b["errors"]["train"], a["errors"]["train"])

    def test_locked_and_mixed_support(self):
        xyz, job = fixture()
        cameras = turntable.solve(job)["views"]
        fixed = dict(mode="calibrated", views=cameras, tracks=job["tracks"], holdout=["v6"])
        fixed["tracks"]["weak"] = {"v1": [510, 330], "v6": [520, 341]}
        fixed["views"]["twin"] = copy.deepcopy(cameras["v1"])
        fixed["tracks"]["repeated"] = {"v1": [510, 330], "twin": [510, 330]}
        fixed["tracks"]["outlier"] = copy.deepcopy(fixed["tracks"]["p1"])
        fixed["tracks"]["outlier"]["v2"][1] += 40
        result = turntable.solve(fixed)
        self.assertEqual(set(result["rejected"]), {"weak", "repeated"})
        p = result["points"]["outlier"]
        self.assertLess(np.linalg.norm(p["xyz"]-xyz[1]), .01)
        self.assertGreater(p["observations"]["v2"]["error_px"], 38)
        self.assertEqual(p["worst_view"], "v2")
        self.assertEqual(p["max_error_px"], p["observations"]["v2"]["error_px"])
        self.assertNotIn("scale", result)
        self.assertEqual(result["views"], cameras)

    def test_no_depth_from_nearly_parallel_or_opposite_rays(self):
        cam = lambda angle: turntable.orbit_camera(angle, 0, 1000, [400, 400], 4, [0, 0, 0])
        for angle in (.1, 180):
            job = dict(mode="calibrated", views={"a": cam(0), "b": cam(angle)},
                       tracks={"point": {"a": [400, 400], "b": [400, 400]}})
            with self.assertRaisesRegex(ValueError, "parallax"):
                turntable.solve(job)

    def test_no_mirrors_or_behind_camera(self):
        a = turntable.orbit_camera(0, 0, 100, [0, 0], 1, [0, 0, 0])
        b = turntable.orbit_camera(90, 0, 100, [0, 0], 1, [0, 0, 0])
        # Extension of both rays toward [2,-2,0] is behind both optical centres.
        job = dict(mode="calibrated", views={"a": a, "b": b},
                   tracks={"p": {"a": [-200, 0], "b": [200, 0]}})
        with self.assertRaisesRegex(ValueError, "behind"):
            turntable.solve(job)
        b["right"] = (-np.asarray(b["right"])).tolist()
        with self.assertRaisesRegex(ValueError, "right-handed"):
            turntable.solve(job)

    def test_refuse_unsupported_inputs(self):
        for edit in (lambda j: j.update(mode="drawing"),
                     lambda j: j.update(holdout=["absent"]),
                     lambda j: j["views"]["v4"].update(azimuth_deg=360),
                     lambda j: j["tracks"]["p0"].update(v1=[np.nan, 10]),
                     lambda j: j.update(tracks={"p0": j["tracks"]["p0"]}),
                     lambda j: j["orbit"].update(focal_px=0)):
            _, job = fixture()
            edit(job)
            with self.assertRaises(ValueError):
                turntable.solve(job)

    def test_cli_round_trip(self):
        _, job = fixture()
        with tempfile.TemporaryDirectory() as name:
            entry, out = [Path(name)/p for p in ("in.json", "out.json")]
            entry.write_text(json.dumps(job), encoding="utf-8")
            subprocess.run([sys.executable, str(HERE/"turntable.py"), entry, out],
                           check=True, capture_output=True)
            report = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(set(report["points"]), set(job["tracks"]))
            self.assertLess(report["errors"]["holdout"]["max_px"], .0001)
