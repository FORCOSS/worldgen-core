"""Structural terrain driven by caller-supplied range axes."""

from dataclasses import dataclass

import numpy as np

from .grid import PARENT_CELL_M, interpolate


@dataclass(frozen=True)
class StructureSpec:
    """Coordinates and widths in metres. The selected spine sets the bedding direction."""

    seed: int
    center: tuple[float, float]
    radius: float
    ridges: tuple
    axis: int = 0

    def __post_init__(self):
        if (
            not self.ridges
            or not np.isfinite(self.radius)
            or self.radius <= 0
            or np.shape(self.center) != (2,)
            or not np.isfinite(self.center).all()
        ):
            raise ValueError(
                "Expected a plateau with a finite center, positive radius and one or more ridges"
            )
        for points, width in self.ridges:
            a = np.asarray(points)
            if (
                a.ndim != 2
                or a.shape[1] != 2
                or len(a) < 2
                or not np.isfinite(a).all()
                or width <= 0
                or not np.isfinite(width)
                or np.any(np.all(a[1:] == a[:-1], axis=1))
                or np.array_equal(a[0], a[-1])
            ):
                raise ValueError("Invalid ridge points or width")


DIRECTIONS = np.arange(16) * (np.pi / 8)
GX = np.cos(DIRECTIONS).astype(np.float32)
GY = np.sin(DIRECTIONS).astype(np.float32)


def transition(value, lower, upper):
    t = np.clip((value - lower) / (upper - lower), 0, 1)
    return t * t * (3 - 2 * t)


def noise(x, y, stream, seed):
    """C2 gradient noise on an absolute lattice with independently keyed streams."""
    ix = np.floor(x).astype(np.int64)
    iy = np.floor(y).astype(np.int64)
    dx = (x - ix).astype(np.float32)
    dy = (y - iy).astype(np.float32)
    ix = ix.astype(np.uint32)
    iy = iy.astype(np.uint32)

    def corner(cx, cy):
        key = (
            (ix + cx) * np.uint32(0x9E3779B1)
            ^ (iy + cy) * np.uint32(0x85EBCA77)
            ^ np.uint32((seed + stream * 0xC2B2AE3D) & 0xFFFFFFFF)
        )
        key ^= key >> 16
        key *= np.uint32(0x7FEB352D)
        key ^= key >> 15
        key *= np.uint32(0x846CA68B)
        key ^= key >> 16
        direction = key & 15
        return GX[direction] * (dx - cx) + GY[direction] * (dy - cy)

    u = dx**3 * (dx * (6 * dx - 15) + 10)
    v = dy**3 * (dy * (6 * dy - 15) + 10)
    a, b = corner(0, 0), corner(1, 0)
    c, d = corner(0, 1), corner(1, 1)
    low = a + u * (b - a)
    high = c + u * (d - c)
    return (low + v * (high - low)) * np.float32(1.55)


class Structure:
    """Structural axes from the atlas spines, sampled on the parent grid."""

    def __init__(self, parent, x, y, spec):
        self.seed = spec.seed
        x0 = int(x[0] // PARENT_CELL_M) - 6
        y0 = int(y[0] // PARENT_CELL_M) - 6
        east = (np.arange(x0, int(x[-1] // PARENT_CELL_M) + 7) + 0.5) * PARENT_CELL_M
        south = (np.arange(y0, int(y[-1] // PARENT_CELL_M) + 7) + 0.5) * PARENT_CELL_M
        self.origin = (x0, y0)
        east, south = np.meshgrid(east, south)
        anchor = np.asarray(spec.center)
        self.anchor = anchor
        self.plateau = np.exp(
            -0.4 * ((east - anchor[0]) ** 2 + (south - anchor[1]) ** 2) / spec.radius**2
        )

        # Keep a fixed structural frame through the plateau. Spine distance
        # strengthens the relief but cannot shear or compress its coordinates.
        start, end = np.asarray(spec.ridges[spec.axis][0])[[0, -1]]
        self.tangent = (end - start) / np.linalg.norm(end - start)
        weight = np.zeros(east.shape)
        for points, half_width in spec.ridges:
            points = np.asarray(points)
            width = 900 * (half_width / 1000)
            for a, b in zip(points[:-1], points[1:]):
                direction = b - a
                fraction = np.clip(
                    ((east - a[0]) * direction[0] + (south - a[1]) * direction[1])
                    / np.dot(direction, direction),
                    0,
                    1,
                )
                distance_squared = (east - a[0] - fraction * direction[0]) ** 2 + (
                    south - a[1] - fraction * direction[1]
                ) ** 2
                weight += np.exp(-0.5 * distance_squared / width**2)
        self.uplift = 1 - np.exp(-weight)

        row = np.clip(
            np.rint(south[:, 0] / PARENT_CELL_M - 0.5).astype(int),
            0,
            parent.shape[0] - 1,
        )
        col = np.clip(
            np.rint(east[0] / PARENT_CELL_M - 0.5).astype(int), 0, parent.shape[1] - 1
        )
        coarse = parent.height[row[:, None], col].astype(np.float64)
        north = np.take(
            parent.height, np.clip(row - 2, 0, parent.shape[0] - 1), axis=0
        )[:, col]
        south = np.take(
            parent.height, np.clip(row + 2, 0, parent.shape[0] - 1), axis=0
        )[:, col]
        west = parent.height[row[:, None], np.clip(col - 2, 0, parent.shape[1] - 1)]
        east = parent.height[row[:, None], np.clip(col + 2, 0, parent.shape[1] - 1)]
        ring = np.stack((north, south, west, east, coarse))
        self.relief = np.ptp(ring, axis=0)
        self.eastward_grade = (east - west) / (4 * PARENT_CELL_M)
        self.southward_grade = (south - north) / (4 * PARENT_CELL_M)

    def at(self, x, y):
        return tuple(
            interpolate(field, x, y, origin=self.origin)
            for field in (
                self.plateau,
                self.uplift,
                self.relief,
                self.eastward_grade,
                self.southward_grade,
            )
        )


def bedrock(parent, context, x, y, *, materials=True):
    """Return pre-fluvial structural residual and optional physical layers."""

    def field(x, y, stream):
        return noise(x, y, stream, context.seed)

    parent_m = interpolate(parent.height, x, y)
    wet = interpolate(parent.precipitation, x, y)
    land = parent.land_weight(x, y)
    plateau, uplift, relief_m, grade_x, grade_y = context.at(x, y)
    x = x[None, :] - context.anchor[0]
    y = y[:, None] - context.anchor[1]
    along, across = context.tangent
    u = along * x + across * y
    v = along * y - across * x

    dry = 1 - transition(wet, 62, 236)
    upland = transition(parent_m, 500, 2200)
    east_facies = transition(x, -690_000, 110_000).astype(np.float32)
    bedded_province = np.clip(plateau, 0, 1) * upland * (0.37 + 0.63 * east_facies)
    bedding = bedded_province * (0.48 + 0.52 * dry)
    rough = transition(relief_m, 140, 950)
    warp_x = field(x / 13300, y / 12500, 1) * 1450
    warp_y = field(x / 11800, y / 14100, 2) * 1530

    # Long open slopes take their aspect from the immutable atlas gradient.
    # Fixed directional noise functions keep their world-space derivatives.
    east_weight = (grade_x**2 + 0.000022) / (grade_x**2 + grade_y**2 + 0.000044)
    down_east = field((x + warp_x) / 11600, (y + warp_y) / 3400, 3)
    down_south = field((x + warp_x) / 3900, (y + warp_y) / 11300, 4)
    downslope = east_weight * down_east + (1 - east_weight) * down_south
    spur = field((u + warp_x) / 4700, (v + warp_y) / 5200, 5)
    hills = field((x + warp_x) / 15400, (y + warp_y) / 17300, 6)
    texture = field((u + warp_x) / 1280, (v + warp_y) / 1040, 7)

    # Resistant mesa tops survive above rounded skirts. The underlying
    # potential varies over kilometres, while the shelf edge is concentrated
    # on the harder flank. A second family gives open rolling highland.
    potential = 0.59 * downslope + 0.38 * spur + 0.32 * hills + 0.068 * texture
    ledge = transition(potential - 0.018 * texture, 0.19, 0.245)
    skirt = transition(potential, -0.34, 0.205)
    mesa = 0.69 * ledge + 0.31 * skirt
    rock_country = bedding * (0.64 + 0.36 * transition(hills, -0.52, 0.24))
    gully_potential = -downslope - 0.20 * spur + 0.07 * texture
    incision = (25 + 50 * rock_country + 20 * rough) * transition(
        gully_potential, 0.15, 0.64
    )
    incision += (10 + 16 * bedding) * transition(-spur + 0.26 * texture, 0.35, 0.78)
    outcrop = (1 - 0.55 * ledge) * transition(texture + 0.16 * spur, 0.54, 0.86)
    relief = (
        (25 + 46 * upland) * hills
        + (12 + 46 * upland + 28 * uplift) * downslope
        + (0.34 * spur + 0.11 * texture) * (31 + 64 * upland + 30 * rough)
        + (mesa - 0.26) * rock_country * (104 + 117 * rough)
        + 26 * outcrop * (0.26 + 0.74 * rock_country)
        - incision
    )

    # Mildly dipping contacts follow the same stable structural frame, with
    # a broad fold and staggered exposure at discontinuous joint sets.
    reference = 0.0065 * v + 0.0038 * u
    fold = 47 * field(u / 17600, v / 15300, 8)
    joint_a = field((u + 0.61 * warp_y) / 720, (v + warp_x) / 1100, 9)
    joint_b = field((x + 0.31 * y) / 660, (y - 0.31 * x) / 460, 10)
    joints = np.maximum(
        1 - transition(abs(joint_a), 0.019, 0.24),
        0.72 * (1 - transition(abs(joint_b), 0.015, 0.24)),
    )
    phase = (parent_m + relief - reference - fold + 4 * joints * rock_country) / 154
    phase -= np.floor(phase)
    bench = 0.70 * transition(phase, 0.30, 0.55) + 0.30 * transition(phase, 0.72, 0.94)
    relief += (bench - phase) * 154 * rock_country * (0.47 + 0.20 * skirt)
    relief -= joints**2 * (0.7 + 3.8 * bedding) * transition(potential, -0.12, 0.34)
    grain = field(x / 179, y / 226, 11) + 0.22 * field(x / 66, y / 72, 12)
    relief += grain * (0.9 + 1.8 * rough + 1.7 * rock_country)
    if not materials:
        return relief * land

    cap = transition(phase, 0.32, 0.40) * (1 - transition(phase, 0.57, 0.66))
    secondary_bench = transition(phase, 0.70, 0.78) * (
        1 - transition(phase, 0.91, 0.99)
    )
    geology = np.where(
        bedded_province + 0.17 * spur > 0.42,
        np.where(cap > 0.55, 1, np.where(secondary_bench > 0.53, 3, 2)),
        4,
    ).astype(np.uint8)
    geology[land == 0] = 0
    hard = np.clip(
        0.40
        + 0.27 * (1 - bedding)
        + bedding * (0.63 * cap + 0.46 * secondary_bench)
        - 0.17 * joints
        + 0.06 * texture,
        0,
        1,
    )
    permeability = np.clip(
        0.21
        + 0.39 * joints
        + 0.20 * bedding * secondary_bench
        - 0.08 * cap
        + 0.04 * spur,
        0,
        1,
    )
    weathering = np.clip(
        0.25 + 0.44 * (1 - hard) + 0.23 * (1 - dry) + 0.15 * grain, 0, 1
    )
    return dict(
        parent_m=parent_m,
        relief_m=relief * land,
        land=land,
        geology=geology,
        resistance=hard * land,
        permeability=permeability * land,
        fracture=joints * land,
        bedding_m=phase * 154 * land,
        incision_m=incision * land,
        weathering=weathering * land,
    )
