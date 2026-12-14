"""Targeted checks for deterministic G3 scatter and the 0.4 m contact contract."""

import unittest

import numpy as np

from worldgen_core.cover import KINDS, generate_cover, substrate_map

from worldgen_core.cover_surface import Surface


def study():
    shape = 111, 121
    rows, cols = np.indices(shape)
    z = (0.06 * rows + 0.03 * cols).astype(np.float32)
    valley = (cols >= 53) & (cols <= 63)
    water = np.where(valley, 0.28, 0).astype(np.float32)
    moist = np.full(shape, 0.32, dtype=np.float32)
    wet = moist + 0.43 * np.exp(-(((cols - 58) / 8.5) ** 2))
    fields = {
        "origin_xy_m": np.array([-16.0, 21.0]),
        "spacing_m": np.array(0.4),
        "height_m": z,
        "soil": np.where(cols < 72, 1, 2).astype(np.uint8),
        "soil_depth_m": np.full(shape, 0.37),
        "rock": np.full(shape, 5, dtype=np.uint8),
        "fracture": np.full(shape, 0.65),
        "exposed": np.full(shape, 0.22),
        "resistance": np.full(shape, 0.68),
        "bedding": np.full(shape, 0.5),
        "moisture": moist,
        "wetness": np.stack((moist, wet, wet)),
        "water_depth_m": np.stack((water * 0.45, water, water * 0.85)),
        "scenario_names": np.array(["dry_summer", "thaw", "storm"]),
    }
    ref = {
        "world_origin_east_north_mm": [300000, -450000],
        "routes": {"approach": [[-10.0, 28.0], [2.0, 38.0], [3.0, 40.0]]},
    }
    return fields, ref


def generate(fields, ref, **kwargs):
    return generate_cover(
        fields["origin_xy_m"],
        fields,
        ref,
        spacing_m=float(fields["spacing_m"]),
        **kwargs,
    )


class CoverTests(unittest.TestCase):
    def test_scatter_has_stable_ids_and_consistent_cropped_results(self):
        fields, ref = study()
        full = generate(fields, ref)
        self.assertGreater(len(full.placements), 30)
        self.assertEqual(len(np.unique(full.placements["id"])), len(full.placements))
        self.assertEqual(set(full.stats["counts"]), set(KINDS.values()))
        sliced = {
            k: v[..., 12:73, 18:83] if v.shape[-2:] == (111, 121) else v
            for k, v in fields.items()
        }
        sliced["origin_xy_m"] = fields["origin_xy_m"] + np.array([18, 12]) * 0.4
        bounds = [0, 33, 12, 45]
        whole = generate(fields, ref, bounds_xy_m=bounds).placements
        local = generate(sliced, ref, bounds_xy_m=bounds).placements
        np.testing.assert_array_equal(whole, local)

    def test_elevation_uses_exact_mesh_triangle_and_finite_normal(self):
        fields, ref = study()
        fields = {
            key: value[..., :2, :2] if value.shape[-2:] == (111, 121) else value
            for key, value in fields.items()
        }
        fields["height_m"] = np.array([[0, 2], [4, 8]], dtype=np.float32)
        surface = Surface.registered([0, 0], fields, 1)
        heights, normals = surface.contact(np.array([750, 250]), np.array([250, 750]))
        np.testing.assert_allclose(heights, [3, 4])
        np.testing.assert_allclose(normals[0], np.array([-2, 1, 6]) / np.sqrt(41))
        np.testing.assert_allclose(normals[1], np.array([-4, 1, 4]) / np.sqrt(33))

    def test_damp_cover_requires_actual_water_and_thaw_response(self):
        fields, ref = study()
        observed = generate(fields, ref).placements
        damp = observed[observed["kind"] == 4]
        self.assertGreater(len(damp), 0)
        self.assertTrue(np.all(damp["thaw_vigor"] > damp["vigor"]))
        dry_fields = {**fields, "water_depth_m": np.zeros_like(fields["water_depth_m"])}
        self.assertEqual(generate(dry_fields, ref).stats["counts"]["damp_cover"], 0)
        flooded = {
            **fields,
            "water_depth_m": np.full_like(fields["water_depth_m"], 0.1),
        }
        self.assertEqual(len(generate(flooded, ref).placements), 0)

    def test_substrate_classes_require_distinct_source_profiles(self):
        fields, ref = study()
        code = substrate_map(np.array([0, 1, 2, 1, 0]))
        np.testing.assert_array_equal(code, [0, 1, 2, 1, 0])
        self.assertEqual(
            generate(fields, ref).stats["substrate_vertices"]["fine_alluvium"],
            np.count_nonzero(fields["soil"] == 2),
        )
        self.assertGreater(np.count_nonzero(fields["soil"] == 2), 0)
        fields["soil"][0, 0] = 4
        with self.assertRaisesRegex(ValueError, "Invalid G3 soil ID"):
            generate(fields, ref)

    def test_usable_routes_keep_blockers_out(self):
        fields, ref = study()
        first = generate(fields, ref).placements
        self.assertGreater(np.count_nonzero(first["kind"] == 2), 0)
        blocker = first[first["kind"] == 2][0]
        xy = [float(blocker["x_m"]), float(blocker["y_m"])]
        protected = {**ref, "routes": {**ref["routes"], "new_route": [xy]}}
        second = generate(fields, protected).placements
        self.assertNotIn(blocker["id"], second["id"])
        np.testing.assert_array_equal(
            first[first["kind"] == 2][1:]["id"], second[second["kind"] == 2]["id"]
        )
