"""Corridor geometry, terrain-dependent bend preference and a bending-energy fit."""

from hashlib import sha256

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d, map_coordinates
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve

MAX_LATERAL_M = 250.0


def length(xy):
    return np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]


def points_at(xy, stations, samples):
    return np.stack([np.interp(samples, stations, axis) for axis in xy.T], axis=-1)


def sample(field, xy, cell_m):
    coords = np.moveaxis(xy[..., ::-1] / cell_m - 0.5, -1, 0)
    return map_coordinates(field, coords, order=1, mode="nearest").astype(
        np.float64, copy=False
    )


def _smooth_fraction(x):
    t = np.clip(x, 0, 1)
    return t * t * (3 - 2 * t)


def _noise(s, typical_scale, rng):
    # Irregular world-keyed wavelengths and asymmetric lobes. This is a soft
    # preference in an under-constrained valley, with no route forced by phase.
    positions = [-typical_scale]
    while positions[-1] < s[-1] + typical_scale:
        positions.append(positions[-1] + float(rng.uniform(0.58, 1.57) * typical_scale))
    heights = rng.normal(0.0, 0.9, len(positions))
    return np.tanh(CubicSpline(positions, heights, bc_type="natural")(s))


def _rng(origin, inlet, seed):
    anchor = np.rint((np.asarray(origin) + inlet) * 1000).astype("<i8")
    material = seed.encode("utf-8") + anchor.tobytes()
    return np.random.default_rng(
        int.from_bytes(sha256(material).digest()[:8], "little")
    )


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-8)


def plan_frame(guide, height, resistance, cell_m, q, origin, seed):
    base_s = length(guide)
    # At least one optimization sample per pair of 12 m cells.
    n = max(4, int(np.ceil(base_s[-1] / (2 * cell_m))) + 1)
    stations = np.linspace(0, base_s[-1], n)
    stride = stations[1]
    xy = points_at(guide, base_s, stations)
    base = sample(height, xy, cell_m)
    rock = np.clip(sample(resistance, xy, cell_m), 0.0, 1.0)
    approx = gaussian_filter1d(xy, sigma=max(1, 48 / stride), axis=0, mode="nearest")
    heading = _unit(np.gradient(approx, axis=0))
    across = np.column_stack((-heading[:, 1], heading[:, 0]))
    offsets = np.linspace(-MAX_LATERAL_M, MAX_LATERAL_M, 41)
    cross = xy[:, None, :] + across[:, None, :] * offsets[None, :, None]
    z_cross = sample(height, cross, cell_m) - base[:, None]
    limits = np.array(height.shape[::-1]) * cell_m
    on_raster = np.all((cross >= 0.0) & (cross <= limits), axis=-1)
    profile = gaussian_filter1d(base, sigma=max(1, 120.0 / stride), mode="nearest")
    slope = np.clip(-np.gradient(profile, stations), 0.0, 0.8)

    # Good alluvial ground supports broad bends. Steep gradients and flanks
    # allow progressively less lateral motion, especially in competent rock.
    allowance = 5.5 + 13.0 * (1.0 - rock)
    admissible = (
        on_raster
        & (z_cross <= allowance[:, None])
        & (z_cross >= -1.15 * allowance[:, None])
    )
    mid = len(offsets) // 2
    for region in (slice(mid, None), slice(mid, None, -1)):
        admissible[:, region] = np.logical_and.accumulate(admissible[:, region], axis=1)
    left = np.min(np.where(admissible, offsets, 0.0), axis=1)
    right = np.max(np.where(admissible, offsets, 0.0), axis=1)
    openness = np.clip((right - left) / 420.0, 0.0, 1.0)
    flow_width = np.clip(0.58 + 1.55 * np.sqrt(q), 0.58, 12.0)
    freedom = (0.32 + 0.68 * openness) * (1.0 - 0.30 * rock) / (1.0 + 6.0 * slope)
    rng = _rng(origin, guide[0], seed)
    macro = _noise(stations, 790.0 + 28 * flow_width, rng) * (
        220.0 * freedom + 70.0 * openness
    )
    meso = _noise(stations, 245.0 + 12 * flow_width, rng) * (31.0 * freedom)

    # Smoothing a sharp guide bend rounds its inside corner symmetrically.
    # Add weaker outside-bank preference downstream of a resolved turn where
    # the wetted reach has space to migrate. Fine ripples taper out in rock.
    broad = gaussian_filter1d(xy, sigma=max(1, 175.0 / stride), axis=0, mode="nearest")
    tangent = np.gradient(broad, axis=0)
    bearing = np.unwrap(np.arctan2(tangent[:, 1], tangent[:, 0]))
    curvature = np.gradient(bearing, stations)
    lag = 95.0 + 0.33 * (right - left) + 2.8 * flow_width
    downstream_curvature = np.interp(stations - lag, stations, curvature, left=0.0)
    bank_migration = -np.tanh(315.0 * downstream_curvature) * (
        125.0 * freedom * openness
    )
    wish = macro + meso + bank_migration
    want = np.clip(wish[:, None], left[:, None], right[:, None])
    z_cost = np.maximum(0.0, z_cross) ** 2 + np.maximum(0.0, -z_cross - 2.5) ** 2
    costs = (offsets - want) ** 2 / (26.0 + 35.0 * openness[:, None]) ** 2
    costs += 0.09 * z_cost / (1.0 + openness[:, None])
    costs += (offsets / 280.0) ** 2
    # Use a continuous centre of gravity for the transverse target instead of
    # stepping between adjacent near-identical transect samples.
    weights = np.where(admissible, np.exp(-costs), 0.0)
    desired = (weights @ offsets) / weights.sum(axis=1)
    bank_width = float(np.clip(1.25 + 2.6 * np.sqrt(q), 1.25, 30.0))
    open_ground = _smooth_fraction((openness - 0.39) / 0.47)
    gentle = _smooth_fraction((0.037 - slope) / 0.027)
    loose = 0.24 + 0.76 * _smooth_fraction((0.82 - rock) / 0.53)
    preference = _noise(stations, 67.0 + 10.0 * bank_width, rng)
    nearby_banks = (
        preference * min(47.0, 3.0 + 1.9 * bank_width) * open_ground * gentle * loose
    )
    return (
        stations,
        xy,
        base,
        across,
        desired,
        rock,
        slope,
        openness,
        nearby_banks,
        bank_width,
    )


def elastic_fit(stations, targets, weights, scale):
    """Minimize weighted target error plus squared curvature and pin the gates."""
    n = len(stations)
    step = stations[1]
    second = diags(
        (np.ones(n - 2), np.full(n - 2, -2.0), np.ones(n - 2)),
        (0, 1, 2),
        shape=(n - 2, n),
        format="csc",
    )
    bending = diags((scale[1:-1] / step) ** 4, format="csc")
    membrane = diags(weights, format="csc") + second.T @ bending @ second
    displacement = targets.copy()
    interior = slice(1, -1)
    edge = np.arange(n)[[0, -1]]
    forcing = (
        weights[interior, None] * targets[interior]
        - membrane[interior, :][:, edge] @ targets[edge]
    )
    displacement[interior] = spsolve(membrane[interior, interior], forcing)
    return displacement


def proposed_axis(frame, height, cell_m, scale, bend_strength, bank_adjustment):
    (
        stations,
        original,
        base,
        normal,
        desired,
        rock,
        slope,
        openness,
        nearby_banks,
        bank_width,
    ) = frame
    # Pin a short transition near the two surveyed gates and allow stronger
    # smoothing where raw direction flips without a topographic constraint.
    ease = _smooth_fraction(np.minimum(stations, stations[-1] - stations) / 110.0)
    weight = 1.0 + 1.4 * (1.0 - openness) + 2.0 * slope
    wish = original + (desired * ease * bend_strength)[:, None] * normal
    stiffness = (
        scale * (0.61 + 0.72 * openness + 0.10 * (1.0 - rock)) / (1.0 + 1.8 * slope)
    )
    centre = elastic_fit(stations, wish, weight, stiffness)

    # Reweight terrain conflicts in the same energy system. Soft limits keep
    # the interpolation continuously curved and are independently validated.
    upper = 4.0 + 8.0 * (1.0 - rock)
    for _ in range(4):
        rise = sample(height, centre, cell_m) - base
        raise_price = np.maximum(0.0, rise - upper) + np.maximum(
            0.0, -rise - 1.5 * upper
        )
        lat = np.linalg.norm(centre - original, axis=1)
        pin = np.minimum(
            50.0, 0.32 * raise_price**2 + 0.04 * np.maximum(0.0, lat - 190.0) ** 2
        )
        if pin.max() < 0.0025:
            break
        shifted = (weight[:, None] * wish + pin[:, None] * original) / (weight + pin)[
            :, None
        ]
        centre = elastic_fit(stations, shifted, weight + pin, stiffness)
    tangent = _unit(np.gradient(centre, axis=0))
    inward = np.column_stack((-tangent[:, 1], tangent[:, 0]))
    short_target = (bank_adjustment * nearby_banks * ease)[:, None] * inward
    bank_stiffness = np.full(len(stations), 13.0 + 1.05 * bank_width)
    short_bends = elastic_fit(stations, short_target, weight, bank_stiffness)
    return centre + short_bends, np.linalg.norm(short_bends, axis=1)
