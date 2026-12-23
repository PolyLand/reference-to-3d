"""Exercise the public CLIs on numeric fixtures without a Blender installation."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

SCRIPTS = Path(__file__).resolve().parents[1] / 'skills/reference-to-3d/scripts'


class MeasurementTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def raster(self, name, data):
        path = self.root / (name + '.png')
        Image.fromarray(data.astype(np.uint8)).save(path)
        return path

    def task(self, name, *args):
        cmd = [sys.executable, '-B', '-X', 'utf8', str(SCRIPTS / (name + '.py')), *map(str, args)]
        proc = subprocess.run(cmd, cwd=self.root, capture_output=True, encoding='utf8', timeout=30)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        return json.loads(proc.stdout)

    def data(self, contents):
        file = self.root / '输入.json'
        file.write_text(json.dumps(contents, ensure_ascii=False), encoding='utf8')
        return file

    def test_handle_gap(self):
        ref = np.full((24, 24), 255)
        ref[6:18, 6:18] = 0
        tight = ref.copy()
        tight[6:18, 6:9] = 255
        m = self.task('compare_masks', self.raster('ref', ref), self.raster('tight', tight))
        self.assertEqual(m['candidate_only_pixels'], 36)
        self.assertEqual(m['reference_only_pixels'], 0)
        self.assertAlmostEqual(m['iou'], 432 / 468)

    def test_3d_profile_and_missing_feature(self):
        src = self.data({'units': 'mm', 'traces': [
            {'id': 'rail', 'reference': [[0,0,0],[10,0,0]], 'candidate': [[10,0,2],[0,0,2]]},
            {'id': 'foot', 'reference': [[0,0,0],[0,1,0]], 'candidate': None}]})
        rail, foot = self.task('compare_traces', src, '--step', .5)['traces']
        for direction in ('reference_to_candidate', 'candidate_to_reference'):
            self.assertAlmostEqual(rail[direction]['p90'], 2.)
        self.assertEqual(foot['status'], 'missing_candidate')

    def test_edge_offset_and_empty_region(self):
        ink = np.full((24, 40), 255)
        ink[5, 2:19] = 0
        src = self.data({'image_size': [40,24], 'traces': [
            {'id': 'rim', 'reference': [[3,8],[17,8]]},
            {'id': 'leg', 'reference': [[21,5],[28,5]], 'roi': [20,0,20,12]}]})
        rim, leg = self.task('compare_drawn_edges', src, self.raster('ink', ink))['traces']
        self.assertAlmostEqual(rim['p90_px'], 3.)
        self.assertEqual(leg['status'], 'no_candidate_edge')

    def test_shadow_and_negative_control(self):
        light = np.full((16, 16), 200)
        shaded = light.copy()
        shaded[4:12, 4:10] -= 25
        cast = self.raster('cast', shaded)
        control = self.raster('control', light)
        mask = self.raster('mask', np.full_like(light, 255))
        report = self.task('compare_cast_shadows', '--a', cast, control, '--b', control, control,
                           '--receiver', mask, '--delta', 12)
        self.assertEqual([v['darkened_px'] for v in report['lights']], [48, 0])
        self.assertEqual(report['both_lights_px'], 0)
