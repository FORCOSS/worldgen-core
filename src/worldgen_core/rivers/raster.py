"""Sample a continuous curve and assign its simple D8 graph without snapping the axes."""

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial import cKDTree

from .model import length


@dataclass(frozen=True)
class Planform:
    yx: np.ndarray
    axis_xy_m: np.ndarray
    distance_m: np.ndarray
    curve_xy_m: np.ndarray
    curve_station_m: np.ndarray
    report: dict


def dense_curve(knots_s, knots_xy, max_step=1.5):
    profile = CubicSpline(knots_s, knots_xy, axis=0, bc_type="natural")
    subdivisions = max(2, int(np.ceil(knots_s[-1] / (max_step * 0.75))))
    for _ in range(4):
        time = np.linspace(0.0, knots_s[-1], subdivisions + 1)
        xy = profile(time)
        xy[[0, -1]] = knots_xy[[0, -1]]
        speed = np.linalg.norm(profile(time, 1), axis=1)
        stations = length(xy)
        if np.max(np.diff(stations)) <= max_step:
            return xy, stations, float(np.min(speed))
        subdivisions *= 2
    raise ValueError("Could not sample C2 planform at its required spacing")


def _cross(a, b):
    return a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]


def has_self_contact(curve):
    """Reject nonadjacent segment contact even inside one receiver cell."""
    step = np.diff(curve, axis=0)
    reach = np.max(np.linalg.norm(step, axis=1))
    pairs = cKDTree(curve[:-1]).query_pairs(2.0 * reach + 1e-8, output_type="ndarray")
    pairs = pairs[np.abs(pairs[:, 0] - pairs[:, 1]) > 1]
    if not len(pairs):
        return False
    i, j = pairs.T
    a, b = curve[i], curve[i + 1]
    c, d = curve[j], curve[j + 1]
    upper = np.minimum(np.maximum(a, b), np.maximum(c, d))
    lower = np.maximum(np.minimum(a, b), np.minimum(c, d))
    overlap = np.all(upper >= lower - 1e-9, axis=1)
    ca, da = _cross(b - a, c - a), _cross(b - a, d - a)
    ac, bc = _cross(d - c, a - c), _cross(d - c, b - c)
    return bool(np.any(overlap & (ca * da <= 1e-12) & (ac * bc <= 1e-12)))


def _supercover(raster, stations, cell_m):
    starts = np.r_[0, np.flatnonzero(np.any(np.diff(raster, axis=0), axis=1)) + 1]
    ends = np.r_[starts[1:] - 1, len(raster) - 1]
    half_step = np.r_[0.0, np.diff(stations) / 2.0]
    between = np.r_[half_step[1:], 0.0]
    stack = []
    omitted = 0
    for a, b in zip(starts, ends):
        # Halfway to the adjacent dense samples estimates the true ownership
        # interval at the edge. A tiny corner touch need not own a graph node.
        occupied = stations[b] - stations[a] + half_step[a] + between[b]
        stack.append((raster[a], (a + b) // 2, occupied))
        while len(stack) >= 3:
            first, middle, last = stack[-3:]
            distance = np.max(np.abs(first[0] - last[0]))
            if middle[2] > 0.16 * cell_m or distance > 1:
                break
            if distance == 0:
                keeper = first if first[2] >= last[2] else last
                stack[-3:] = [(keeper[0], keeper[1], first[2] + last[2])]
            else:
                stack.pop(-2)
            omitted += 1
    return stack, omitted


def rasterize(curve, stations, height_shape, cell_m):
    ij = np.floor(curve[:, ::-1] / cell_m).astype(np.int32)
    if np.any((ij < 0) | (ij >= height_shape)):
        raise ValueError(
            "Continuous curve leaves the regional surface before its outlet"
        )
    nodes, omitted = _supercover(ij, stations, cell_m)
    yx = np.asarray([node[0] for node in nodes])
    if len(yx) < 2 or np.any(np.max(np.abs(np.diff(yx, axis=0)), axis=1) != 1):
        raise ValueError("Continuous curve crosses non-neighbouring receiver cells")
    if len(np.unique(yx, axis=0)) != len(yx):
        raise ValueError("Continuous curve revisits a receiver cell")
    middle = np.asarray([node[1] for node in nodes])
    middle[0], middle[-1] = 0, len(ij) - 1
    profile = stations[middle]
    axis = curve[middle]
    if not np.all(np.diff(profile) > 0) or not np.array_equal(
        np.floor(axis[:, ::-1] / cell_m), yx
    ):
        raise ValueError(
            "Axis sections must increase downstream within their own raster cell"
        )
    return yx, axis, profile, omitted
