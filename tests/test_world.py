"""Public controls for the shared numerical stages, using no archived assets."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from worldgen_core.grid import Parent
from worldgen_core.terrain import sample_window, FIELD_UNITS
from worldgen_core.season import simulate_water, route_to_outlet
from worldgen_core.drainage_solver import solve
from worldgen_core.island import island
from worldgen_core.world import generate


class WorldTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.world = generate("FORCOSS", 97)

    def test_registered_outputs(self):
        w = self.world
        np.testing.assert_array_equal(w.height_m / 8500, island("FORCOSS", 97))
        self.assertTrue(np.all(w.precipitation_mm >= 0))
        self.assertGreater(w.temperature_c.std(), 1)
        self.assertGreater(len(w.rivers), 0)
        self.assertGreater(np.unique(w.biome).size, 5)
        self.assertFalse(w.biome[w.water != 0].any())
        with TemporaryDirectory() as tmp:
            file = Path(tmp) / "world.npz"
            w.save(file)
            with np.load(file, allow_pickle=False) as layers:
                self.assertEqual(
                    set(layers.files),
                    {
                        "height_m",
                        "temperature_c",
                        "precipitation_mm",
                        "water",
                        "biome",
                        "river_order",
                    },
                )
                for name in layers.files:
                    self.assertEqual(layers[name].shape, (97, 97))
                    self.assertTrue(np.isfinite(layers[name]).all())

    def test_resolution_and_overlap(self):
        start = 48 * 6000
        outer = self.world.region(start, start, 130, 128)
        inner = self.world.region(start + 12 * 9, start + 12 * 5, 60, 55)
        self.assertEqual(set(outer), set(FIELD_UNITS))
        for name, value in inner.items():
            np.testing.assert_array_equal(outer[name][5:60, 9:69], value)
        fine = self.world.region(start + 5, start + 5, 128, 128, 2)
        for name in ["height_m", "geology", "resistance"]:
            np.testing.assert_array_equal(outer[name][:22, :22], fine[name][::6, ::6])

    def test_conservation_and_protection(self):
        h = np.arange(100, dtype=np.float32).reshape(10, 10) * 8 + 900
        water = np.zeros_like(h, dtype=bool)
        parent = Parent(h, h * 0.5, water)
        fields = sample_window(parent, self.world.structure, 18000, 18000, 100, 100, 60)
        self.assertAlmostEqual(
            float(fields["height_m"].mean(dtype=float)), float(h[3, 3]), places=2
        )
        water[3, 3] = True
        protected = sample_window(
            parent, self.world.structure, 18000, 18000, 100, 100, 60
        )
        np.testing.assert_array_equal(protected["height_m"], protected["parent_m"])
        self.assertFalse(protected["rock"].any())

    def test_inland_soils_and_drainage(self):
        d = self.world.drainage(48 * 6000, 48 * 6000, 192, 192)
        self.assertTrue(np.any(d["channel"]))
        self.assertGreater(float(d["cut_m"].sum()), 0)
        self.assertLessEqual(
            float(d["deposit_m"].sum()), float(d["cut_m"].sum()) + 0.01
        )
        self.assertTrue(np.all(d["receiver"].ravel()[d["outlet"]] == -1))
        for k in ("habitat", "moisture"):
            self.assertTrue(np.all((d[k] >= 0) & (d[k] <= 1)))
        with self.assertRaises(ValueError):
            solve(np.zeros((10, 10), np.float32), [2**32])

    def test_seasonal_budget(self):
        p = np.array([120.0, 360.0, 0.0])
        y = simulate_water(
            np.array([-20.0, 8.0, 10.0]),
            np.array([12.0, 36.0, 26.0]),
            p,
            weather_seed=33,
        )
        np.testing.assert_allclose(y.daily_mm["precipitation"].sum(axis=0), 2 * p)
        self.assertFalse(y.daily_mm["melt"][:, 0].any())
        self.assertGreater(y.daily_mm["melt"][:, 1].sum(), 0)
        runoff = y.daily_mm["runoff"]
        t = route_to_outlet(
            runoff, np.array([4.0, 43.2, 15.0]), np.array([0.95, 0.8, 1.0])
        )
        np.testing.assert_allclose(
            t.arrival_m3.sum(0) + t.loss_m3.sum(0) + t.stock_m3[-1], runoff.sum(0)
        )
