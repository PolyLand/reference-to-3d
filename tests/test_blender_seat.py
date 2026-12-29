"""Cold-open a bevelled shell and compare surface seats to Blender's ray cast."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

BLENDER = os.environ.get("BLENDER_EXE") or shutil.which("blender")
SCRIPTS = Path(__file__).resolve().parents[1] / "skills" / "reference-to-3d" / "scripts"


def native():
    import bpy
    import bmesh
    import numpy as np
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree

    sys.path.insert(0, str(SCRIPTS))
    from station_surface import Patch, ray_seat

    bpy.ops.wm.read_factory_settings(use_empty=True)
    t = np.linspace(-2., 2., 29)
    grid = [[[x, np.sin(a)*(1+.09*x), np.cos(a)*(1-.08*x)+.13*x] for a in t]
            for x in [0, .25, .65, .9, 1.]]
    patch = Patch(grid, outward=[0, 0, 1])
    verts, tri = patch.mesh(.07)
    m = bpy.data.meshes.new("Shell")
    m.from_pydata(verts.tolist(), [], tri.tolist())
    m.update()
    obj = bpy.data.objects.new("Guard", m)
    bpy.context.scene.collection.objects.link(obj)
    obj.location = (2, -1, 3)
    obj.rotation_euler = (.15, .3, 1.1)
    obj.scale = (.75, 1.1, 1.)
    b = obj.modifiers.new("Rolled rim", "BEVEL")
    b.segments, b.width, b.limit_method, b.angle_limit = 2, .01, "ANGLE", .5
    out = Path(sys.argv[-1]).resolve()/"shell.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(out))
    bpy.ops.wm.open_mainfile(filepath=str(out), use_scripts=False)
    obj = bpy.data.objects["Guard"]
    e = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    assert len(e.data.vertices) > len(verts)
    bm = bmesh.new()
    bm.from_mesh(e.data)
    assert all(x.is_manifold and x.is_contiguous for x in bm.edges)
    assert bm.calc_volume(signed=True) > 0
    bm.free()
    mw = e.matrix_world
    xyz = np.array([tuple(mw @ v.co) for v in e.data.vertices])
    e.data.calc_loop_triangles()
    faces = np.array([tuple(f.vertices) for f in e.data.loop_triangles])
    tree = BVHTree.FromPolygons(xyz.tolist(), faces.tolist(), all_triangles=True)
    for u, v in ((.12, .14), (.32, .66), (.77, .43), (.92, .91)):
        s = patch.seat(u, v)
        n = (mw.to_3x3().inverted().transposed() @ Vector(s.axes[:, 2])).normalized()
        p = mw @ Vector(s.point) + .15*n
        heading = mw.to_3x3() @ Vector(s.axes[:, 0])
        hit = ray_seat(xyz, faces, p, -n, reach=.21, heading=heading)
        point, normal, _, _ = tree.ray_cast(p, -n, .21)
        assert np.linalg.norm(hit.point - point) < 1e-5
        assert np.dot(hit.axes[:, 2], normal) > .9999
    print("Checked evaluated triangles in world coordinates")


@unittest.skipUnless(BLENDER, "Set BLENDER_EXE to test the native DCC")
class BlenderSeat(unittest.TestCase):
    def test_evaluated_guard(self):
        with TemporaryDirectory() as folder:
            result = subprocess.run([BLENDER, "-b", "--factory-startup", "--disable-autoexec",
                                     "--python-exit-code", "1", "-P", str(Path(__file__).resolve()),
                                     "--", "native", folder], cwd=folder, timeout=90,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    text=True, encoding="utf-8", errors="replace")
            self.assertEqual(result.returncode, 0, result.stdout[-2200:])


if __name__ == "__main__" and "--" in sys.argv and sys.argv[-2] == "native":
    native()
