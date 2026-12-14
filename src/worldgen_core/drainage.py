"""Lithology-sensitive tributary profiles and the derived soil layer."""

import numpy as np
from scipy import ndimage

from . import drainage_solver as solver

CELL_M = 12.0
CELL_KM2 = CELL_M**2 / 1e6
GULLY_KM2 = 0.14
TRIBUTARY_KM2 = 0.78
SOILS = {
    0: "exposed bedrock",
    1: "talus",
    2: "shallow colluvium",
    3: "upland soil",
    4: "alluvium",
    5: "channel bed",
}


def channels(grid, stem):
    classification = np.zeros(grid.area.shape, np.uint8)
    classification[grid.area >= np.ceil(GULLY_KM2 / CELL_KM2)] = 1
    classification[grid.area >= np.ceil(TRIBUTARY_KM2 / CELL_KM2)] = 2
    classification.ravel()[stem] = 3
    return classification


def slope_of(height):
    dy, dx = np.gradient(height, CELL_M)
    return np.hypot(dy, dx)


def _edge_taper(shape):
    y = np.arange(shape[0], dtype=np.float32)
    x = np.arange(shape[1], dtype=np.float32)
    y = np.minimum(y, shape[0] - 1 - y)
    x = np.minimum(x, shape[1] - 1 - x)
    return np.minimum(np.minimum(y[:, None], x[None, :]) / 6, 1)


def incise(height, grid, channel, resistance, permeability, protect):
    grade = slope_of(height)
    area = np.ascontiguousarray(grid.area, dtype=np.float32) * np.float32(CELL_KM2)
    power = np.power(np.minimum(area / GULLY_KM2, 80), 0.24)
    power *= 0.38 + 1.65 * np.power(np.minimum(grade / 0.18, 1.8), 0.45)
    power *= (1.22 - 0.85 * resistance) * (1.12 - 0.38 * permeability)

    allowed = (0.8 + 5.5 * (1 - resistance)) * _edge_taper(height.shape)
    allowed[protect | (grid.filled - height > 0.75)] = 0.0
    active = (channel > 0) & (channel < 3) & (allowed > 0)
    if not np.any(active):
        return height.copy(), np.zeros_like(height), np.zeros_like(height), 0.0

    center_cut = np.minimum(0.82 * power, allowed).astype(np.float32, copy=False)
    center_cut[~active] = 0.0
    profile_limit = np.where(active, allowed, np.float32(0.0))
    solver.channel_profile(height, grid, channel, profile_limit, center_cut)

    # Spread the longitudinal bed cut across lithology-sensitive cross sections.
    # An uncarved contour is never used as a seed for an incision profile.
    distance, (iy, ix) = ndimage.distance_transform_edt(
        center_cut <= 0, sampling=CELL_M, return_indices=True
    )
    radius = 19 + 27 * np.minimum(np.sqrt(area), 2.4) * (1.15 - 0.46 * resistance)
    shoulder = np.clip(1 - distance.astype(np.float32) / radius[iy, ix], 0, 1)
    carved = height - np.minimum(center_cut[iy, ix] * shoulder**1.7, allowed)
    cut = height - carved

    capacity = np.clip((0.31 - grade) * 0.90, 0.0, 0.28)
    capacity *= _edge_taper(height.shape)
    capacity[protect | (grid.filled - height > 0.25)] = 0.0
    deposit, exported_depth = solver.sediment(carved, grid, channel, cut, capacity)
    return carved, cut, deposit, exported_depth


def sample_physical(source, field, x, y):
    x_floor, y_floor = np.floor(x).astype(np.int32), np.floor(y).astype(np.int32)
    x_min, y_min = int(x_floor.min()), int(y_floor.min())
    x_max, y_max = int(x_floor.max()) + 2, int(y_floor.max()) + 2
    if y_min < 0 or y_max > source.shape[0] or x_min < 0 or x_max > source.shape[1]:
        raise ValueError(f"{field} does not cover the requested regional grid")
    patch = np.asarray(source[y_min:y_max, x_min:x_max], dtype=np.float32)
    dx = (x - x_floor).astype(np.float32)
    dy = (y - y_floor).astype(np.float32)[:, None]
    left = x_floor - x_min
    top = y_floor - y_min
    columns = patch[:, left] * (1 - dx) + patch[:, left + 1] * dx
    return columns[top] * (1 - dy) + columns[top + 1] * dy


def ground_fields(
    precip,
    temperature,
    parent_height,
    height,
    grid,
    channel,
    resistance,
    permeability,
    rock,
    deposit,
):
    temperature = temperature.copy()
    temperature -= 0.0065 * (height - parent_height)
    slope = slope_of(height)
    hollow = np.clip(
        (ndimage.gaussian_filter(height, sigma=4.5, mode="nearest") - height) / 5,
        -1,
        1,
    )
    distance, hand = solver.channel_distance(height, grid, channel, CELL_M)
    ponding = grid.filled - height
    # Channel-relative height only signifies alluvium where the terrain itself
    # descends toward a channel. Potential spill flats remain separate.
    valley = (
        (distance <= 145)
        & (hand >= -0.15)
        & (hand < 5)
        & (slope < 0.25)
        & (ponding < 0.2)
        & (hollow > -0.45)
    )
    slope_mobility = np.clip((slope - 0.17) / 0.73, 0, 1)
    weathering = np.clip(precip / 450, 0.04, 1)
    depth = (0.21 + 0.56 * (1 - resistance) + 0.23 * weathering) * (
        1 - 0.89 * slope_mobility
    ) + 0.20 * hollow
    depth = np.clip(depth, 0.02, 1.5)
    talus = ((slope > 0.48) & (slope < 0.95) & (hollow > 0.24)) | (rock == 6)
    exposed = (
        (depth < 0.18)
        | (slope > 0.98)
        | ((rock == 1) & (resistance > 0.82) & (hollow < -0.27))
    )
    bed = ((channel > 0) & (ponding < 0.2)) | (channel == 3)
    depth[talus] = np.maximum(0.32, depth[talus])
    depth[exposed] = np.minimum(0.11, depth[exposed])
    depth[valley] = np.maximum(0.65, depth[valley]) + 0.7 * (1 - slope[valley] / 0.25)
    depth += deposit
    depth[bed] = np.minimum(0.56, 0.08 + 0.7 * (1 - resistance[bed]) * depth[bed])

    soil = np.full(height.shape, 3, np.uint8)
    soil[(depth < 0.48) | (rock == 7)] = 2
    soil[talus] = 1
    soil[exposed] = 0
    soil[valley | (deposit > 0)] = 4
    soil[bed] = 5

    runoff_focus = np.exp(-distance / 115) * np.exp(-np.maximum(hand, 0) / 4.5)
    runoff_focus *= np.where(ponding < 0.2, 1.0, np.float32(0.22))
    moisture = np.clip(
        0.035
        + 0.53 * weathering
        + 0.29 * runoff_focus
        + 0.15 * np.maximum(hollow, 0)
        + 0.10 * depth
        - 0.23 * slope_mobility
        - 0.15 * permeability,
        0,
        1,
    )
    warmth = np.clip((temperature + 8) / 14, 0, 1)
    habitat = np.clip(
        warmth
        * np.sqrt(moisture)
        * np.minimum(depth / 0.9, 1)
        * (1 - 0.66 * slope_mobility),
        0,
        1,
    )
    habitat[bed] *= 0.28
    return soil, depth, moisture, habitat


def refine(fields, precipitation, temperature, parent_height):
    """Incise an inland 12 m window with open edges and no imposed main stem."""
    height = np.ascontiguousarray(fields["height_m"], dtype=np.float32)
    rock = fields["rock"]
    resistance, permeability = (
        np.asarray(fields[k], dtype=np.float32) for k in ("resistance", "permeability")
    )
    if not all(
        a.shape == height.shape and np.isfinite(a).all()
        for a in (
            rock,
            resistance,
            permeability,
            precipitation,
            temperature,
            parent_height,
        )
    ):
        raise ValueError("All regional layers must be finite and registered")
    if not rock.all():
        raise ValueError("Regional incision requires an inland window")
    stem = np.empty(0, np.int32)
    protect = np.zeros(height.shape, bool)
    grid = solver.solve(height, stem)
    carved, cut, deposit, _ = incise(
        height, grid, channels(grid, stem), resistance, permeability, protect
    )
    final = carved + deposit
    resolved = solver.solve(final, stem)
    channel = channels(resolved, stem)
    soil, depth, moisture, habitat = ground_fields(
        precipitation,
        temperature,
        parent_height,
        final,
        resolved,
        channel,
        resistance,
        permeability,
        rock,
        deposit,
    )
    return dict(
        height_m=final,
        receiver=resolved.receiver,
        outlet=resolved.outlet,
        area_km2=resolved.area.astype(np.float32) * np.float32(CELL_KM2),
        channel=channel,
        soil=soil,
        depth_m=depth,
        moisture=moisture,
        habitat=habitat,
        fill_m=resolved.filled - final,
        fill_before_m=grid.filled - height,
        cut_m=cut,
        deposit_m=deposit,
    )
