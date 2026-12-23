"""Run against an empty Blender scene. No pre-existing .blend or project scripts."""
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest

from PIL import Image, ImageChops

RENDER = Path(__file__).resolve().parents[1] / 'skills/reference-to-3d/scripts/render_clay.py'
BLENDER = os.environ.get('BLENDER_EXE') or shutil.which('blender')
# A lidded flask with a rounded shoulder and independently editable cap.
SCENE = """
import bpy
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.mesh.primitive_cylinder_add(vertices=32, radius=.7, depth=2.2)
body = bpy.context.object
body.name = '瓶身'
profile = body.modifiers.new('Shoulder', 'BEVEL')
profile.width = .23
profile.segments = 5
bpy.ops.object.shade_smooth()
bpy.ops.mesh.primitive_cylinder_add(vertices=24, radius=.34, depth=.32, location=(0,0,1.23))
bpy.context.object.parent = body
"""


@unittest.skipUnless(BLENDER, 'Set BLENDER_EXE to run Blender integration checks')
class BottleTest(unittest.TestCase):
    def render(self, folder, mode, *camera):
        target = self.root / folder
        cmd = [BLENDER, '-b', '--factory-startup', '--python-exit-code', '1',
               '--python-expr', SCENE, '-P', str(RENDER), '--', '--root', '瓶身',
               '--mode', mode, '--samples', '3', '--out', str(target), *map(str, camera)]
        result = subprocess.run(cmd, cwd=self.root, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, encoding='utf-8', errors='replace', timeout=120)
        self.assertEqual(result.returncode, 0, result.stdout[-2400:])
        report = json.loads((target / 'cameras.json').read_text('utf-8'))
        self.assertEqual(report['surface_instances'], 2)
        return report

    def test_bottle(self):
        with TemporaryDirectory() as tmp:
            self.root = Path(tmp)
            clay = self.render('clay', 'clay', '--views', 'front', '--size', '208x240')
            previous = self.root / 'clay/cameras.json'
            for mode in ['lines', 'normals']:
                plan = self.render(mode, mode, '--reuse', previous)
                for key in ['views', 'stage', 'size', 'pixel_aspect']:
                    self.assertEqual(plan[key], clay[key])
            with Image.open(self.root / 'clay/front.png') as im:
                self.assertEqual(im.size, (208, 240))
                self.assertEqual(im.getchannel('A').getextrema(), (0, 255))
            with Image.open(self.root / 'lines/front-lines.png') as im:
                low, high = im.convert('L').getextrema()
                self.assertGreater(high - low, 90)
            with Image.open(self.root / 'normals/front-native.png') as a, \
                 Image.open(self.root / 'normals/front-flat.png') as b:
                self.assertEqual(a.size, b.size)
                self.assertIsNotNone(ImageChops.difference(a.convert('RGB'), b.convert('RGB')).getbbox())
