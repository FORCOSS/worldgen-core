import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from worldgen_core.island import colors, island, write_obj, write_png


class IslandTests(unittest.TestCase):
    def test_seed_and_styles(self):
        heights = island("sample", 33)
        np.testing.assert_array_equal(heights, island("sample", 33))
        self.assertFalse(np.array_equal(heights, island("other", 33)))
        self.assertTrue(np.all(heights[[0, -1], :] < 0))
        self.assertTrue(np.all(heights[:, [0, -1]] < 0))
        self.assertGreater(heights.max(), 0)
        self.assertFalse(np.array_equal(colors(heights), colors(heights, "ember")))

    def test_exports(self):
        with TemporaryDirectory() as folder:
            out = Path(folder)
            heights = island("test", 17)
            write_png(out / "a.png", heights)
            self.assertTrue((out / "a.png").read_bytes().startswith(b"\x89PNG"))
            write_obj(out / "a.obj", heights)
            lines = (out / "a.obj").read_text().splitlines()
            self.assertEqual(len([s for s in lines if s.startswith("v ")]), 289)
            self.assertEqual(len([s for s in lines if s.startswith("f ")]), 512)
