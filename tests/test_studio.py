"""Offline checks. No film frames or GPU needed."""

import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from collections import Counter
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from studio.paths import group, calibrated, RUNS, unpack
from studio.cli import SHOTS, END
from studio.layout import HEIGHT, BOX, ANCHORS, vertical
from studio.native import compile_native
from studio.exports import ply


class Timeline(unittest.TestCase):
    def test_every_frame(self):
        self.assertEqual(END, 1527)
        self.assertEqual([n for s in SHOTS for n in range(s["start"], s["end"])], list(range(END)))
        counts = Counter(group(n).split("-")[0] for n in range(END))
        self.assertEqual(counts, {"portraits": 78, "run": 262, "row": 149, "stage": 1038})
        for n in range(END):
            if group(n) == "stage":
                continue
            d = calibrated(n)
            self.assertEqual(d.shape, (504, 672) if group(n) == "portraits" else (540, 720))
            self.assertTrue(np.isfinite(d).all() and np.ptp(d) > 0, msg=n)

    def test_unsigned_depth_codec(self):
        # Subtraction wraps at 65536. Decode along scanlines, never across them.
        raw = np.array([[65535, 1, 2, 0], [0, 3, 65533, 0]], dtype="<u2")
        packed = np.diff(raw, axis=1, prepend=np.zeros((len(raw), 1), "<u2"))
        np.testing.assert_equal(unpack(packed), raw)

    def test_inset_and_anchors(self):
        x, y, w, h = BOX.T
        self.assertEqual(len(HEIGHT), END)
        self.assertTrue(np.all((x > 0) & (y >= 0) & (x + w <= 1080) & (y + h <= 1920 - HEIGHT)))
        np.testing.assert_allclose(h, w * 0.75, atol=0.01)
        for n, entry in ANCHORS.items():
            a, b, side, (u, v), title, detail = entry
            self.assertTrue(
                a <= int(n) <= b and abs(side) == 1 and 0 <= u <= 1080 and 0 <= v <= HEIGHT[int(n)],
                msg=n,
            )

    def test_top_and_inset_use_different_inputs(self):
        film = np.full((1080, 1440, 3), 91, "u1")
        reference = np.full_like(film, 34)
        image = vertical(
            235, reference, film, np.zeros((744, 1080, 3), "u1"), [["CLAY"], [], False], SHOTS
        )
        self.assertEqual(image.shape, (1920, 1080, 3))
        np.testing.assert_equal(image[470, 200], [34] * 3)
        np.testing.assert_equal(image[940, 800], [91] * 3)


class Geometry(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        compile_native()

    def test_z_and_edge_flags(self):
        from portraits.geom import blank, draw

        out = blank(16, 16)
        pts = np.array([[1, 1, 2], [1, 14, 2], [14, 1, 2]], "f")
        normals = np.tile([0.0, 0.0, 1.0], (3, 1))
        for dz, tag in [(0, 6), (-3, 9)]:
            draw(out, pts + [0, 0, dz], np.array([[0, 1, 2, 4]]), normals, np.full(3, tag))
        self.assertEqual(out[3, 3, 4], 6)
        self.assertGreater(out[5, 1, 5], 0.95)
        self.assertEqual(out[1, 5, 5], 0)
        self.assertLess(out[14, 14, 0], 0)

    def test_runner_priors_and_scatter(self):
        from runner.inputs import met
        from runner.project import cloud, pose

        for start, end in RUNS:
            for n in (start, end - 1):
                z, k, cam = met(n)
                self.assertEqual(z.shape, (1080, 1440))
                self.assertGreater(z.max(), 0)
                self.assertGreater(k[0], 0)
        z = np.full((8, 8), 2500, "u2")
        a = np.full(z.shape, 255, "u1")
        c = np.full((*z.shape, 3), 201, "u1")
        k = np.array([17, 4, 4], "f")
        cam = pose(0, 0, 1, 0)
        src = (z, a, c, [0, 0], k, cam)
        out = np.zeros_like(c)
        self.assertEqual(cloud(src, out, cam, k, env=np.zeros_like(z, "f")), 64)
        self.assertGreater(out[3, 3, 0], 150)

    def test_binary_point_export(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "a.ply"
            ply(path, [[1, 2, -3]], [[11, 21, 31]])
            head, data = path.read_bytes().split(b"end_header\n")
            self.assertIn(b"element vertex 1", head)
            self.assertEqual(struct.unpack("<fffBBB", data), (1, 2, -3, 11, 21, 31))

    def test_offline_viewer(self):
        with TemporaryDirectory() as folder:
            subprocess.run(
                [sys.executable, str(ROOT / "rebuild.py"), "demo"],
                cwd=folder,
                check=True,
                env={**os.environ, "REBUILD_OUT": folder},
            )
            glb = (Path(folder) / "geometry.glb").read_bytes()
            magic, version, size, length, chunk = struct.unpack_from("<4sIIII", glb)
            self.assertEqual((magic, version, size, chunk), (b"glTF", 2, len(glb), 0x4E4F534A))
            doc = json.loads(glb[20 : 20 + length])
            self.assertEqual(len(doc["meshes"]), 2)
            self.assertEqual(len(doc["cameras"]), 1)
            self.assertTrue(doc["animations"])
            html = (Path(folder) / "geometry.html").read_text()
            for key in (
                "GLB_TOKEN",
                "REF_TOKEN",
                "JS_TOKEN",
                "GLSL_VERTEX_SOURCE",
                "GEOMETRY_ONLY",
                "LIGHT_DIR",
                "WIRE_COLOR",
            ):
                self.assertNotIn(key, html)
            js = html.split("<script>")[-1].split("</script>")[0]
            self.assertIn("gl.VERTEX_SHADER", js)
            if shutil.which("node"):
                subprocess.run(["node", "--check"], input=js, text=True, check=True)


if __name__ == "__main__":
    unittest.main()
