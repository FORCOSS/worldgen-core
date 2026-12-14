"""Place loose rock, dry vegetation and damp cover on a fine triangular surface."""

from dataclasses import dataclass
import numpy as np
from .cover_seed import (
    ALGORITHM,
    DEFAULT_SEED,
    coherent,
    key,
    lattice,
    prevailing_wind,
    uniform,
)
from .cover_surface import (
    Surface,
    directional_surveys,
    route_tree,
    support_mask,
    water_near,
)

KINDS = {1: "talus", 2: "block", 3: "dry_tuft", 4: "damp_cover"}
SUBSTRATE = {0: "rock", 1: "colluvium", 2: "fine_alluvium"}
PITCH_MM = {1: 850, 2: 4800, 3: 1450, 4: 950}
HALO_MM = 2300
DTYPE = np.dtype(
    [
        ("id", "<u8"),
        ("cohort_id", "<u8"),
        ("kind", "u1"),
        ("material", "u1"),
        ("substrate", "u1"),
        ("x_m", "<f8"),
        ("y_m", "<f8"),
        ("east_mm", "<i8"),
        ("north_mm", "<i8"),
        ("height_m", "<f8"),
        ("normal_xyz", "<f4", (3,)),
        ("radius_m", "<f4"),
        ("height_above_m", "<f4"),
        ("yaw_deg", "<f4"),
        ("age_years", "<f4"),
        ("vigor", "<f4"),
        ("thaw_vigor", "<f4"),
        ("slope_deg", "<f4"),
        ("route_clearance_m", "<f4"),
        ("seasonal_wetness", "<f4"),
    ]
)


@dataclass(frozen=True)
class CoverResult:
    placements: np.ndarray
    substrate: np.ndarray
    stats: dict


def substrate_map(soil):
    """The G3 local surface already assigns bedrock, colluvium and alluvium."""
    return np.asarray(soil, dtype=np.uint8)


def confidence(kind, fields):
    (
        soil,
        depth,
        fracture,
        exposed,
        rock,
        hardness,
        bedding,
        incline,
        walls,
        moist,
        dry,
        thaw,
        wet,
        shelter,
        cluster,
        talus_m,
    ) = fields
    colluvium = soil == 1
    alluvium = soil == 2
    rooted = (colluvium | alluvium) & (depth >= 0.12) & (exposed < 0.65)
    scree = np.clip(talus_m / 0.10, 0, 1)
    gravel = (
        0.25 * colluvium
        + 0.24 * fracture
        + 0.20 * exposed
        + 0.24 * (walls > 28)
        + 0.28 * scree
    )
    if kind == 1:
        eligible = colluvium | (fracture > 0.18) | (walls > 28) | (scree > 0.12)
        return (0.035 + 0.40 * gravel) * cluster * (incline < 29) * eligible
    if kind == 2:
        probability = (
            0.035
            + 0.48 * fracture
            + 0.18 * (walls > 31)
            + 0.09 * bedding
            + 0.10 * scree
        ) * cluster
        return probability * (
            (incline < 24)
            & (hardness > 0.28)
            & (rock > 0)
            & ((fracture > 0.16) | ((walls > 31) & colluvium))
        )
    if kind == 3:
        available = np.clip((moist - 0.075) / 0.25, 0, 1) * (
            1 - 0.50 * np.clip((moist - 0.37) / 0.28, 0, 1)
        )
        return (
            0.61
            * cluster
            * available
            * (0.28 + 0.72 * shelter)
            * (rooted & (incline < 27))
        )
    season_gain = np.clip((thaw - dry) / 0.35, 0, 1)
    qualify = (
        rooted
        & (incline < 23)
        & (wet > 0.025)
        & (thaw > 0.48)
        & (moist > 0.14)
        & (season_gain > 0.10)
    )
    return (
        (0.56 + 0.4 * alluvium)
        * cluster
        * (0.30 + 0.70 * shelter)
        * season_gain
        * qualify
    )


def distribution(kind, ids, cohort, dry, thaw, shelter):
    variation = uniform(ids, 5)
    age = 0.66 * uniform(cohort, 6) + 0.34 * uniform(ids, 6)
    if kind == 1:
        radius = 0.045 + variation**2 * 0.150
        height = radius * (0.27 + 0.50 * age)
    elif kind == 2:
        radius = 0.145 + variation**1.7 * 0.315
        height = radius * (0.36 + 0.52 * age)
    elif kind == 3:
        radius = 0.085 + variation * 0.135
        height = (0.075 + 0.185 * age) * (0.58 + 0.42 * shelter)
    else:
        radius = 0.085 + variation * 0.120
        height = (0.055 + 0.145 * age) * (0.72 + 0.28 * shelter)
    if kind < 3:
        zero = np.zeros(len(ids))
        return radius, height, 3 + np.floor(65 * age), zero, zero
    grown = (0.40 + 0.60 * age) * (0.45 + 0.55 * shelter)
    dry_vigor = grown * np.clip(0.25 + 0.78 * dry, 0, 1)
    thaw_vigor = grown * np.clip(0.25 + 0.78 * thaw, 0, 1)
    return (
        radius,
        height,
        0.5 + np.floor(age * (7 if kind == 3 else 4)),
        dry_vigor,
        thaw_vigor,
    )


def choose_candidates(surface, region_south_east, bounds, seed, kind, routes, wind):
    world_bounds = bounds + np.tile(region_south_east, 2)
    east, south, ids = lattice(world_bounds, PITCH_MM[kind], seed, kind)
    x, y = east - region_south_east[0], south - region_south_east[1]
    use = (x >= bounds[0]) & (x < bounds[2]) & (y >= bounds[1]) & (y < bounds[3])
    east, south, x, y, ids = (array[use] for array in (east, south, x, y, ids))
    result = np.empty(0, dtype=DTYPE)
    if not len(ids):
        return result
    height, normals, walls, shelter = directional_surveys(surface, x, y, wind)
    incline = np.degrees(np.arccos(np.clip(normals[:, 1], -1, 1)))
    soil, depth, fracture, exposed, rock, hardness, bedding, moist = (
        surface.sample(name, x, y)
        for name in (
            "soil",
            "soil_depth_m",
            "fracture",
            "exposed",
            "rock",
            "resistance",
            "bedding",
            "moisture",
        )
    )
    wet, dry, thaw = water_near(surface, x, y)
    patch = 0.68 * coherent(east, south, 17_000, seed, kind + 41) + 0.32 * coherent(
        east, south, 5_500, seed, kind + 61
    )
    cluster = np.clip((patch - 0.25) / 0.55, 0, 1) ** 1.25
    talus = (
        surface.sample("talus_m", x, y)
        if "talus_m" in surface.fields
        else np.zeros(len(x))
    )
    probability = confidence(
        kind,
        (
            soil,
            depth,
            fracture,
            exposed,
            rock,
            hardness,
            bedding,
            incline,
            walls,
            moist,
            dry,
            thaw,
            wet,
            shelter,
            cluster,
            talus,
        ),
    )
    cohort = key(east // 8000, south // 8000, seed, kind + 81)
    radius, size, age, vigor, thaw_vigor = distribution(
        kind, ids, cohort, dry, thaw, shelter
    )
    route_dist = (
        routes.query(np.column_stack((x, y)) / 1000)[0]
        if routes is not None
        else np.full(len(x), np.inf)
    )
    margin = 0.85 if kind == 2 else (0.42 if kind == 1 else 0.27)
    chosen = (uniform(ids, 4) < probability) & (route_dist >= radius + margin)
    candidates = np.flatnonzero(chosen)
    picked = candidates[
        support_mask(
            surface, x[chosen], y[chosen], radius[chosen], size[chosen], normals[chosen]
        )
    ]
    result = np.empty(len(picked), dtype=DTYPE)
    values = {
        "id": ids,
        "cohort_id": cohort,
        "kind": np.full(len(ids), kind),
        "material": rock,
        "substrate": substrate_map(soil),
        "x_m": x / 1000,
        "y_m": y / 1000,
        "east_mm": east,
        "north_mm": -south,
        "height_m": height,
        "normal_xyz": normals,
        "radius_m": radius,
        "height_above_m": size,
        "yaw_deg": 360 * uniform(ids, 7),
        "age_years": age,
        "vigor": vigor,
        "thaw_vigor": thaw_vigor,
        "slope_deg": incline,
        "route_clearance_m": np.minimum(route_dist, 999),
        "seasonal_wetness": thaw,
    }
    for name, value in values.items():
        result[name] = value[picked]
    return result


def generate_cover(origin_xy_m, fields, reference, *, spacing_m=0.4, bounds_xy_m=None):
    """Return deterministic potential placements from G3 data in a half-open world window.

    Regional x/y are east/south metres. IDs anchor to an absolute planar lattice
    using the recorded NW region origin in east/north millimetres. Crop callers
    retain a 2.3 m sample halo and the same route reference for matching output.
    """
    surface = Surface.registered(origin_xy_m, fields, spacing_m)
    world = np.asarray(reference["world_origin_east_north_mm"], dtype=np.int64)
    if world.shape != (2,):
        raise ValueError("Invalid cover world origin")
    region_east_south = world * np.asarray([1, -1])
    seed = int(reference.get("seed", DEFAULT_SEED))
    wind = prevailing_wind(seed)
    data_bounds = surface.bounds_mm
    interior = data_bounds + np.array([HALO_MM, HALO_MM, -HALO_MM, -HALO_MM])
    if bounds_xy_m is not None:
        requested = np.rint(np.asarray(bounds_xy_m) * 1000).astype(np.int64)
        if requested.shape != (4,) or np.any(requested[2:] <= requested[:2]):
            raise ValueError("Invalid cover request bounds")
        interior = np.concatenate(
            (
                np.maximum(interior[:2], requested[:2]),
                np.minimum(interior[2:], requested[2:]),
            )
        )
    routes = route_tree(reference)
    if np.any(interior[2:] <= interior[:2]):
        instances = np.empty(0, dtype=DTYPE)
    else:
        instances = np.concatenate(
            [
                choose_candidates(
                    surface, region_east_south, interior, seed, kind, routes, wind
                )
                for kind in KINDS
            ]
        )
        instances.sort(order=("kind", "id"))
    if len(np.unique(instances["id"])) != len(instances):
        raise ValueError("Duplicate stable cover ID")
    material = substrate_map(fields["soil"])
    return CoverResult(
        instances,
        material,
        {
            "algorithm": ALGORITHM,
            "seed": seed,
            "wind_east_south_mm": list(map(int, wind)),
            "raster_bounds_xy_m": (data_bounds / 1000).tolist(),
            "sample_spacing_m": spacing_m,
            "sample_halo_m": HALO_MM / 1000,
            "placement_count": len(instances),
            "counts": {
                name: int(np.count_nonzero(instances["kind"] == code))
                for code, name in KINDS.items()
            },
            "substrate_vertices": {
                name: int(np.count_nonzero(material == code))
                for code, name in SUBSTRATE.items()
            },
            "mean_dry_vigor": float(np.mean(instances["vigor"][instances["kind"] >= 3]))
            if np.any(instances["kind"] >= 3)
            else 0.0,
            "mean_thaw_vigor": float(
                np.mean(instances["thaw_vigor"][instances["kind"] >= 3])
            )
            if np.any(instances["kind"] >= 3)
            else 0.0,
            "status": "terrain-attached potential cover, no biological simulation or gameplay collision",
        },
    )
