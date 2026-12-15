import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from worldgen_core.authored import blend_protected
from worldgen_core.island import write_obj
from worldgen_core.lod import height_scale, overview
from worldgen_core.mountains import hillslope_transport, ridge_weight, shape_valleys
from worldgen_core.world import generate


class ReliefTests(unittest.TestCase):
    def test_authored_lake_keeps_shore_and_blends_change(self):
        old = np.full((41, 41), 80.0, dtype=np.float32)
        old[18:23, 18:23] = 15
        lock = old == 15
        for direction in (1, -1):
            proposed = old + direction * 3600
            revised = blend_protected(proposed, old, lock)
            np.testing.assert_array_equal(revised[lock], old[lock])
            self.assertEqual(revised[20, 23], old[20, 23])
            self.assertEqual(revised[20, 35], proposed[20, 35])
            self.assertLess(float(np.max(abs(np.diff(revised, axis=1)))), 450)
            self.assertTrue(np.all(direction * np.diff(revised[20, 23:]) >= 0))
            np.testing.assert_array_equal(
                blend_protected(proposed, old, ~np.ones_like(lock)), proposed
            )

    def test_outliers_cannot_excavate_ridges(self):
        x = np.array([-3, -1, -0.5, 0, 0.5, 1, 2.63675781])
        np.testing.assert_array_equal(ridge_weight(x), [0, 0, 0.125, 1, 0.125, 0, 0])

    def test_transport_is_conservative_and_respects_boundaries(self):
        z = np.full((17, 17), 500.0, dtype=float)
        z[5, 7] = 6500
        z[3:6, 8] = -15
        z[9, 9] = 8000
        ice = np.zeros_like(z, dtype=bool)
        ice[9, 9] = True
        protected = np.zeros_like(ice)
        protected[6, 7] = True
        active = (z > 0) & ~ice & ~protected
        transported = hillslope_transport(z, active)
        self.assertAlmostEqual(transported.sum(), z.sum(), places=6)
        self.assertLess(transported[5, 7], z[5, 7])
        final = shape_valleys(z, z > 0, ice, protected=protected)
        np.testing.assert_array_equal(final[~active], z[~active])
        self.assertLess(final.sum(), transported.sum())
        self.assertTrue(np.all(final[active] > 0))

    def test_erosion_tracks_interior_receivers(self):
        y, x = np.indices((45, 45))
        z = (900 + x * 20 + abs(y - 22) * 18).astype("f")
        out = shape_valleys(z, z > 0, z < 0)
        self.assertGreater(
            float(z[22, 20] - out[22, 20]), float(z[10, 20] - out[10, 20])
        )
        self.assertEqual(out[22, 0], z[22, 0])

    def test_forcoss_control(self):
        w = generate("FORCOSS", 193)
        h = w.height_m
        self.assertGreater(h[74, 79], 3000)
        self.assertLess(abs(h[74, 79] - h[74, 80]), 650)
        self.assertGreater(h.max(), 6000)
        self.assertGreater(len(w.rivers), 0)
        for axis in (0, 1):
            a, b = np.moveaxis(h, axis, 0)[:-1], np.moveaxis(h, axis, 0)[1:]
            self.assertLess(np.max(np.abs(a - b)[(a > 0) & (b > 0)]), 1500)

    def test_scale_and_obj(self):
        self.assertAlmostEqual(height_scale(193, 28, 9) * 6000 / (28 / 192), 9)
        with TemporaryDirectory() as d:
            path = Path(d) / "scale.obj"
            write_obj(path, np.array([[0, 6000, 0], [0, 0, 0]], float) / 8500)
            a, b, *_ = path.read_text().splitlines()
            self.assertEqual(
                float(b.split()[2]), float(b.split()[1]) - float(a.split()[1])
            )

    def test_lod_registration_and_edges(self):
        w = generate("FORCOSS", 97)
        fine = overview(w, 2)
        medium = overview(w, 1)
        np.testing.assert_array_equal(fine[::2, ::2], medium)
        np.testing.assert_array_equal(medium[::2, ::2], w.height_m)
        for start, end in ((0, 48), (48, 96)):
            patch = overview(w, 2, window=(start, 18, end, 81))
            np.testing.assert_array_equal(patch, fine[72:325, start * 4 : end * 4 + 1])
        self.assertTrue(np.isfinite(fine).all())
        self.assertGreater(np.std(fine[1::4, 1::4] - w.height_m[:-1, :-1]), 5)
