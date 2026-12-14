"""Measure curve geometry and terrain demand independently of rendering."""

import numpy as np
from scipy.spatial import cKDTree

from .model import points_at, sample

MIN_GRADE = 0.00015


def required_cut(z, stations):
    a = z + MIN_GRADE * stations
    return a - np.minimum.accumulate(a)


def corridor_checks(curve, stations, yx, profile, guide_xy, height, cell_m):
    nearest, contact = cKDTree(guide_xy).query(curve)
    bed = sample(height, curve, cell_m)
    bed_cut = required_cut(bed, stations)
    grid_bed = height[tuple(yx.T)].astype(np.float64)
    grid_cut = required_cut(grid_bed, profile)
    section_index = np.searchsorted(stations, profile)
    coupled_bed = bed.copy()
    coupled_bed[section_index] = np.minimum(bed[section_index], grid_bed)
    lowered_bed = coupled_bed - required_cut(coupled_bed, stations)
    coupled_cut = max(
        np.max(bed - lowered_bed), np.max(grid_bed - lowered_bed[section_index])
    )
    anchor = sample(height, guide_xy[contact], cell_m)
    rise = bed - anchor
    return {
        "continuous_required_cut_m": float(bed_cut.max()),
        "receiver_required_cut_m": float(grid_cut.max()),
        "coupled_required_cut_m": float(coupled_cut),
        "worst_continuous_cut_station_m": float(stations[np.argmax(bed_cut)]),
        "worst_receiver_cut_yx": yx[np.argmax(grid_cut)].tolist(),
        "deviation_from_guide_m": [
            float(nearest.max()),
            float(np.percentile(nearest, 95)),
        ],
        "maximum_terrain_rise_from_nearest_guide_m": float(np.max(rise, initial=0.0)),
    }


def _angle(u, v):
    determinant = u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]
    scalar = np.sum(u * v, axis=-1)
    return np.abs(np.degrees(np.arctan2(determinant, scalar)))


def _straight_run(xy, s):
    # Use a fixed comparator at each run's start. For the D8 reference this
    # reveals long scalar/grid runs, including oblique lines built by alternation.
    vectors = np.diff(xy, axis=0)
    heading = np.unwrap(np.arctan2(vectors[:, 1], vectors[:, 0]))
    headings = np.degrees(heading)
    first = 0
    best = (0.0, 0, 0)
    for i, angle in enumerate(headings):
        if abs(angle - headings[first]) > 0.75:
            if s[i] - s[first] > best[0]:
                best = (float(s[i] - s[first]), first, i)
            first = i
    if s[-1] - s[first] > best[0]:
        best = (float(s[-1] - s[first]), first, len(s) - 1)
    return {
        "length_m": best[0],
        "start_station_m": float(s[best[1]]),
        "end_station_m": float(s[best[2]]),
    }


def geometry_metrics(curve, stations, bank_width_m):
    probes = {}
    radii = {}
    for window in (12.0, 60.0, 150.0):
        s = np.arange(window, stations[-1] - window + 0.01, max(2.0, window / 5.0))
        if not len(s):
            continue
        start = points_at(curve, stations, s - window)
        mid = points_at(curve, stations, s)
        end = points_at(curve, stations, s + window)
        incoming, outgoing = mid - start, end - mid
        delta = _angle(incoming, outgoing)
        heading = np.degrees(np.arctan2(outgoing[:, 1], outgoing[:, 0]))
        misalign = np.abs((heading + 22.5) % 45.0 - 22.5)
        radius = np.linalg.norm(end - start, axis=1) / (
            2.0 * np.maximum(1e-8, np.sin(np.radians(delta)))
        )
        key = str(int(window))
        probes[key] = {
            "heading_change_deg_max": float(delta.max()),
            "heading_change_deg_p95": float(np.percentile(delta, 95)),
            "within_2deg_of_grid_fraction": float(np.mean(misalign <= 2.0)),
            "closest_grid_heading_deviation_deg_p50": float(
                np.percentile(misalign, 50)
            ),
            "worst_turn_station_m": float(s[np.argmax(delta)]),
        }
        radii[key] = {
            "min_m": float(radius.min()),
            "p05_m": float(np.percentile(radius, 5)),
            "min_bank_width_ratio": float(radius.min() / bank_width_m),
        }
    spacing = np.arange(0.0, stations[-1], 12.0)
    spacing = np.r_[spacing, stations[-1]]
    straight = _straight_run(points_at(curve, stations, spacing), spacing)
    return {
        "length_m": float(stations[-1]),
        "probe_scales_m": probes,
        "bend_radius": radii,
        "longest_straight": straight,
    }
