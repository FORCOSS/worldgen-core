import unittest

import numpy as np

from worldgen_core.rivers import PlanformError, fit
from worldgen_core.rivers.model import length
from worldgen_core.rivers.raster import has_self_contact, rasterize


class PlanformTests(unittest.TestCase):
    def test_right_angle_is_resolved_without_changing_gates(self):
        rows, cols = np.indices((310, 260), dtype=np.float32)
        z = 370.0 - 0.097 * cols - 0.11 * rows
        upstream = np.column_stack((np.full(200, 46), np.arange(200)))
        downstream = np.column_stack((np.arange(47, 310), np.full(263, 199)))
        guide = np.vstack((upstream, downstream))
        plan = fit(z, np.full_like(z, 0.38), guide, bankfull_m3s=3.0)
        expected = (guide[[0, -1], ::-1] + 0.5) * 12.0
        np.testing.assert_array_equal(plan.axis_xy_m[[0, -1]], expected)
        np.testing.assert_array_equal(plan.curve_xy_m[[0, -1]], expected)
        np.testing.assert_array_equal(
            plan.curve_station_m[[0, -1]], plan.distance_m[[0, -1]]
        )
        indices = np.searchsorted(plan.curve_station_m, plan.distance_m)
        np.testing.assert_array_equal(plan.curve_xy_m[indices], plan.axis_xy_m)
        np.testing.assert_array_equal(np.floor(plan.axis_xy_m[:, ::-1] / 12.0), plan.yx)
        self.assertEqual(len(plan.yx), len(np.unique(plan.yx, axis=0)))
        self.assertTrue(np.all(np.diff(plan.distance_m) > 0.0))
        self.assertLessEqual(np.max(np.diff(plan.curve_station_m)), 1.5)
        self.assertLessEqual(plan.report["survey"]["coupled_required_cut_m"], 28.0)
        before = plan.report["guide"]["probe_scales_m"]["12"]["heading_change_deg_max"]
        after = plan.report["geometry"]["probe_scales_m"]["12"][
            "heading_change_deg_max"
        ]
        self.assertLess(after, before * 0.4)
        self.assertFalse(has_self_contact(plan.curve_xy_m))

    def test_flat_window_fit_is_deterministic_and_origin_keyed(self):
        shape = (140, 320)
        height = np.full(shape, 2200.0, dtype=np.float32)
        rock = np.full(shape, 0.3, dtype=np.float32)
        guide = np.column_stack((np.full(320, 70), np.arange(320)))
        first = fit(
            height, rock, guide, origin_xy_m=(6000.0, 12000.0), bankfull_m3s=0.0
        )
        again = fit(
            height, rock, guide, origin_xy_m=(6000.0, 12000.0), bankfull_m3s=0.0
        )
        other = fit(
            height, rock, guide, origin_xy_m=(6000.0, 12400.0), bankfull_m3s=0.0
        )
        np.testing.assert_array_equal(first.curve_xy_m, again.curve_xy_m)
        np.testing.assert_array_equal(first.yx, again.yx)
        self.assertEqual(first.report, again.report)
        self.assertFalse(np.array_equal(first.curve_xy_m, other.curve_xy_m))
        np.testing.assert_array_equal(height, 2200.0)
        self.assertEqual(first.report["status"], "admitted")
        self.assertFalse(has_self_contact(first.curve_xy_m))

    def test_routing_cannot_raise_a_pit_floor_or_cut_beyond_common_budget(self):
        _rows, cols = np.indices((90, 160), dtype=np.float32)
        height = 45.0 + 0.7 * cols
        guide = np.column_stack((np.full(160, 45), np.arange(160)))
        with self.assertRaises(PlanformError) as rejected:
            fit(height, np.full_like(height, 0.7), guide)
        self.assertEqual(rejected.exception.report["status"], "rejected")
        self.assertTrue(
            any(
                attempt.get("coupled_required_cut_m", 0) > 28
                for attempt in rejected.exception.report["attempts"]
            )
        )

    def test_tangent_touch_cannot_create_a_receiver_loop(self):
        curve = np.array(
            [
                [5.0, 11.1],
                [6.0, 11.8],
                [7.0, 12.06],
                [8.0, 11.8],
                [9.0, 11.4],
                [10.0, 11.2],
                [11.0, 11.0],
                [12.1, 10.9],
                [13.2, 10.8],
            ]
        )
        dense = length(curve)
        yx, axis, distance, omitted = rasterize(curve, dense, (3, 5), 12.0)
        np.testing.assert_array_equal(yx, [[0, 0], [0, 1]])
        np.testing.assert_array_equal(axis, curve[[0, -1]])
        np.testing.assert_array_equal(distance, dense[[0, -1]])
        self.assertEqual(omitted, 1)

    def test_self_contact_can_be_hidden_by_cell_ownership(self):
        short = np.array([[1.0, 1.0], [2.0, 2.0], [1.0, 2.0], [2.0, 1.0]])
        self.assertTrue(has_self_contact(short))
        self.assertFalse(has_self_contact(np.array([[0, 0], [1, 0], [2, 0], [3, 1]])))


if __name__ == "__main__":
    unittest.main()
