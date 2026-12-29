"""A curved, twisted enclosure, fitted in model space."""
import collections
from pathlib import Path
import sys
import unittest

import numpy as np

HERE = Path(__file__).resolve().parents[1] / "skills" / "reference-to-3d" / "scripts"
sys.path.insert(0, str(HERE))
from station_surface import Patch, bridge_seat, ray_seat, resample


def make(flip=False):
    return Patch([[(0, 0, .02), (0, .55, .26), (0, 1, .05)],
                  [(.4, 0, -.16), (.38, .55, .15), (.35, 1, .13)],
                  [(1, .1, -.24), (.94, .5, .13), (.91, .86, .32)]],
                 u=[0, 4, 9], v=[0, .55, 1], outward=(0, 0, -1 if flip else 1))


class SurfaceTests(unittest.TestCase):
    def test_bridge_keeps_two_pins_rigid(self):
        arch = make()
        a, b = arch.seat(2., .35), arch.seat(7., .66)
        spacing = np.linalg.norm(a.point-b.point)
        seat = bridge_seat(a, b, spacing=spacing, tolerance=1e-9)
        pins = seat.place([[0, 0, 0], [spacing, 0, 0], [0, 0, .1], [spacing, 0, .1]])
        np.testing.assert_allclose(pins[:2], [a.point, b.point])
        np.testing.assert_allclose(pins[2]-pins[0], pins[3]-pins[1])
        self.assertAlmostEqual(np.linalg.norm(pins[2]-pins[0]), .1)
        self.assertAlmostEqual(np.linalg.det(seat.axes), 1.)
        with self.assertRaisesRegex(ValueError, "spacing"):
            bridge_seat(a, b, spacing=spacing+.03, tolerance=.001)
        with self.assertRaisesRegex(ValueError, "incompatible"):
            bridge_seat(a, make(True).seat(7., .66), spacing=spacing, tolerance=1e-9)

    def test_actual_triangle_and_orientation(self):
        for flip in [False, True]:
            shell = make(flip)
            xyz, tri = shell.mesh(.03)
            for u, v in [(.7, .36), (3, .22), (7, .71), (5, .95)]:
                s = shell.seat(u, v)
                normal = s.axes[:, 2]
                self.assertGreater((-1 if flip else 1) * normal[2], 0.)
                a, b, c = xyz[tri[s.triangle]]
                self.assertAlmostEqual(np.cross(b-a, c-a) @ (s.point-a), 0.)
                self.assertAlmostEqual(np.linalg.det(s.axes), 1.)
                np.testing.assert_allclose(s.axes.T @ s.axes, np.eye(3), atol=1e-12)
                q = ray_seat(xyz, tri, s.point+.25*normal, -normal, reach=.27, heading=s.axes[:, 0])
                np.testing.assert_allclose(q.point, s.point)
                self.assertEqual(q.triangle, s.triangle)
                np.testing.assert_allclose(q.axes, s.axes, atol=1e-12)

    def test_endpoints_and_rigid_fittings(self):
        p = make()
        np.testing.assert_allclose(p.seat(9, 1).point, [.91, .86, .32])
        np.testing.assert_allclose(p.seat(4, .55).point, [.38, .55, .15])
        # Rigid offsets and mounting direction survive a new profile.
        pin = np.array([[0, 0, 0], [.05, 0, 0], [0, .05, 0], [0, 0, .12]])
        for u in (1, 4.8, 8.9):
            s = p.seat(u, .22)
            result = s.place(pin, offset=-.003)
            np.testing.assert_allclose(result[0], s.point-.003*s.axes[:, 2])
            for i in range(4):
                np.testing.assert_allclose(np.linalg.norm(result-result[i], axis=1),
                                           np.linalg.norm(pin-pin[i], axis=1))

    def test_closed_positive_volume_and_thickness(self):
        for flip in [True, False]:
            p = make(flip)
            xyz, tri = p.mesh(.04)
            count = collections.Counter((a, b) for face in tri for a, b in zip(face, np.roll(face, -1)))
            self.assertTrue(all(n == count[b, a] == 1 for (a, b), n in count.items()))
            self.assertEqual(len(xyz)-len(count)//2+len(tri), 2)
            volume = sum(a @ np.cross(b, c) for a, b, c in xyz[tri])/6
            self.assertGreater(volume, .02)
            np.testing.assert_allclose(np.linalg.norm(xyz[9:] - xyz[:9], axis=1), .04)

    def test_arch_uses_middle_of_both_axes_for_outward(self):
        # End lips extend past the equator. Their normals point downward.
        t = np.deg2rad(np.linspace(-120, 120, 21))
        grid = [[[x, np.sin(a), np.cos(a)] for a in t] for x in (0, 1, 2)]
        p = Patch(grid, outward=[0, 0, 1])
        self.assertGreater(p.seat(.5, .5).axes[2, 2], .98)
        self.assertLess(p.seat(.5, 0).axes[2, 2], 0.)

    def test_shared_edge_does_not_depend_on_triangle_order(self):
        p = Patch([[(0, 0, 0), (0, .46, .22), (0, 1, 0)],
                   [(.4, 0, .04), (.4, .50, .31), (.4, 1, .02)],
                   [(1, .1, .1), (1, .58, .28), (1, .91, .06)]],
                  u=[0, .4, 1], v=[0, .5, 1])
        x, tri = p.mesh(.04)
        for u in (.2, .4):
            s = p.seat(u, .5)
            n = s.axes[:, 2]
            for f in (tri, tri[::-1]):
                args = (x, f, s.point+.10*n, -n)
                with self.assertRaisesRegex(ValueError, "Ambiguous"):
                    ray_seat(*args, reach=.16, heading=s.axes[:, 0])
                q = ray_seat(*args, reach=.16, heading=s.axes[:, 0], normal_hint=n)
                np.testing.assert_allclose(q.axes, s.axes, atol=1e-10)
                np.testing.assert_allclose(q.point, s.point, atol=1e-10)

    def test_missed_wall_and_backface(self):
        x, f = Patch([[(0, 0, 0), (0, 1, 0)], [(1, 0, 0), (1, 1, 0)]]).mesh(.05)
        def cast(z, reach=.4, heading=(1, 0, 0)):
            return ray_seat(x, f, [.5, .31, z], [0, 0, -1], reach=reach, heading=heading)
        self.assertAlmostEqual(cast(.1).point[2], 0.)
        with self.assertRaisesRegex(ValueError, "back-facing"):
            cast(-.01)
        with self.assertRaisesRegex(ValueError, "No hit"):
            cast(.6)
        with self.assertRaisesRegex(ValueError, "tangent"):
            cast(.2, heading=(0, 0, 1))

    def test_refuse_foldovers_and_bad_intervals(self):
        for sections in ([[[0, 0, 0], [0, 1, 0]], [[1, 1, 0], [1, 0, 0]]],
                         [[[0, 0, 0], [0, 1, 0]], [[1, 0, 0], [1, 1, 0]], [[.2, 0, 0], [.2, 1, 0]]],
                         [[[0, 0, 0], [0, 1, 0]], [[0, 0, 0], [1, 1, 0]]]):
            with self.assertRaises(ValueError):
                Patch(sections)
        with self.assertRaises(ValueError):
            make().seat(9.01, .4)
        with self.assertRaises(ValueError):
            make().mesh(-.05)
        with self.assertRaises(ValueError):
            make().seat(0, 0, heading=[0, 0, 0])

    def test_matching_by_arclength(self):
        p = resample([(0, 0, 0), (0, 1, 0), (3, 1, 0)], 5)
        np.testing.assert_allclose(p[2], [1, 1, 0])
        with self.assertRaises(ValueError):
            resample([(0, 0, 0), (0, 0, 0)], 5)
