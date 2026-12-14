"""Continuous planform for routed river corridors at regional scale."""

import numpy as np

from .metrics import corridor_checks, geometry_metrics
from .model import length, plan_frame, proposed_axis
from .raster import Planform, dense_curve, has_self_contact, rasterize


class PlanformError(ValueError):
    def __init__(self, report):
        super().__init__("No continuous regional planform passed the fixed bounds")
        self.report = report


def fit(
    height,
    resistance,
    yx,
    *,
    cell_m=12.0,
    bankfull_m3s=1.0,
    origin_xy_m=(0.0, 0.0),
    max_cut_m=28.0,
    seed="river-v1",
):
    """Return a C2 axis and its exact D8 cells, pinned to the two guide gates."""
    height = np.asarray(height)
    resistance = np.asarray(resistance)
    yx = np.asarray(yx)
    if (
        height.ndim != 2
        or resistance.shape != height.shape
        or not np.isfinite(cell_m)
        or cell_m <= 0
        or not np.isfinite(max_cut_m)
        or max_cut_m < 0
    ):
        raise ValueError(
            "Expected aligned terrain fields, finite cut cap and positive cell spacing"
        )
    if not np.all(np.isfinite(height)) or not np.all(
        (resistance >= 0.0) & (resistance <= 1.0)
    ):
        raise ValueError(
            "Terrain heights and normalized rock resistance must be finite"
        )
    if (
        yx.ndim != 2
        or yx.shape[1] != 2
        or len(yx) < 3
        or not np.issubdtype(yx.dtype, np.integer)
    ):
        raise ValueError("Expected at least three ordered guide cells")
    if np.any((yx < 0) | (yx >= height.shape)) or len(np.unique(yx, axis=0)) != len(yx):
        raise ValueError("Guide must be a simple path on the terrain")
    if np.any(np.max(np.abs(np.diff(yx, axis=0)), axis=1) != 1):
        raise ValueError("Guide contains non-adjacent cells")
    q = float(bankfull_m3s)
    if (
        not np.isfinite(q)
        or q < 0
        or np.shape(origin_xy_m) != (2,)
        or not np.all(np.isfinite(origin_xy_m))
    ):
        raise ValueError(
            "Expected finite nonnegative discharge and a finite metric origin"
        )
    guide = (yx[:, ::-1].astype(np.float64) + 0.5) * cell_m
    frame = plan_frame(guide, height, resistance, cell_m, q, origin_xy_m, seed)
    stations = frame[0]
    bank_width = float(np.clip(1.25 + 2.6 * np.sqrt(q), 1.25, 30.0))
    guide_metrics = geometry_metrics(guide, length(guide), bank_width)
    rejection = {
        "cut_limit_m": float(max_cut_m),
        "guide": guide_metrics,
        "attempts": [],
    }
    # Prefer broad deformability. The last two trials reduce the bending force
    # to recover narrow natural gullies without using a snapped guide as output.
    trials = (
        (145.0, 1.0, 1.0),
        (145.0, 1.0, 0.0),
        (106.0, 1.0, 0.65),
        (75.0, 0.95, 0.55),
        (46.0, 0.85, 0.35),
        (30.0, 0.68, 0.0),
        (19.0, 0.50, 0.0),
        (12.0, 0.32, 0.0),
        (7.5, 0.18, 0.0),
    )
    for scale, amplitude, adjustment in trials:
        attempt = {
            "bending_scale_m": scale,
            "bend_preference_strength": amplitude,
            "gentle_channel_adjustment_strength": adjustment,
        }
        rejection["attempts"].append(attempt)
        knots, short_bends = proposed_axis(
            frame, height, cell_m, scale, amplitude, adjustment
        )
        try:
            curve, arc, min_speed = dense_curve(stations, knots)
            stream, axis, section, omitted = rasterize(curve, arc, height.shape, cell_m)
            if has_self_contact(curve):
                raise ValueError("C2 axis intersects itself between receiver stations")
            if min_speed <= 0.05:
                raise ValueError("C2 axis stalls or reverses")
            if not np.array_equal(stream[[0, -1]], yx[[0, -1]]):
                raise ValueError("Continuous receiver changed an inherited gate")
        except ValueError as error:
            attempt["failure"] = str(error)
            continue
        safety = corridor_checks(curve, arc, stream, section, guide, height, cell_m)
        attempt.update(safety)
        if safety["coupled_required_cut_m"] > max_cut_m:
            attempt["failure"] = (
                "Required continuous or receiver cut exceeds the common budget"
            )
            continue
        if safety["deviation_from_guide_m"][0] > 260.0:
            attempt["failure"] = "Curve leaves the verified valley envelope"
            continue
        if safety["maximum_terrain_rise_from_nearest_guide_m"] > 24.0:
            attempt["failure"] = "Curve displaces into a higher flank or crest"
            continue
        metrics = geometry_metrics(curve, arc, bank_width)
        bend_minimum = metrics["bend_radius"].get("12", {}).get("min_m", np.inf)
        if bend_minimum < bank_width / 2.0:
            attempt["failure"] = "Bankfull ribbon exceeds its inner bend radius"
            continue
        report = {
            **rejection,
            "status": "admitted",
            "selected_bending_scale_m": scale,
            "selected_preference_strength": amplitude,
            "geometry": metrics,
            "gentle_channel_adjustment": {
                "strength": adjustment,
                "max_m": float(short_bends.max()),
                "p95_m": float(np.percentile(short_bends, 95)),
                "station_share_above_1m": float(np.mean(short_bends > 1.0)),
            },
            "survey": safety,
            "mean_bankfull_width_proxy_m": bank_width,
            "max_curve_sample_step_m": float(np.diff(arc).max()),
            "min_receiver_arc_step_m": float(np.diff(section).min()),
            "omitted_corner_contacts": omitted,
            "simple_receiver_count": len(stream),
        }
        return Planform(stream, axis, section, curve, arc, report)
    raise PlanformError({**rejection, "status": "rejected"})


__all__ = ["Planform", "PlanformError", "fit"]
