"""Finite-stencil reconstruction of the physical atlas grid."""

import numpy as np

PARENT_CELL_M = 6_000


def _interpolate(data, coordinates, axis, origin, conservative):
    p = coordinates / PARENT_CELL_M - origin
    if not conservative:
        p -= 0.5
    i = np.floor(p).astype(np.int64)
    t = p - i
    if axis == 0:
        t = t[:, None]

    def get(offset):
        return np.take(data, np.clip(i + offset, 0, data.shape[axis] - 1), axis=axis)

    if conservative:
        # Shared values and first derivatives at both faces. The quartic
        # correction has zero value and derivative at the faces and unit mean.
        back, middle, front = get(-1), get(0), get(1)
        left = (7 * (back + middle) - get(-2) - front) / 12
        right = (7 * (middle + front) - back - get(2)) / 12
        left_slope, right_slope = middle - back, front - middle
        mean = (left + right) * 0.5 + (left_slope - right_slope) / 12
        blend = t * t * (3 - 2 * t)
        bubble = t * (1 - t)
        return (
            left
            + (right - left) * blend
            + bubble * (left_slope * (1 - t) - right_slope * t)
            + (middle - mean) * 30 * bubble * bubble
        )

    # Catmull–Rom interpolation through the original point samples.
    a, b, c, d = get(-1), get(0), get(1), get(2)
    return b + (t * 0.5) * (
        (c - a) + t * ((2 * a - 5 * b + 4 * c - d) + t * (-a + 3 * b - 3 * c + d))
    )


def interpolate(data, x, y, *, origin=(0, 0), conservative=False):
    """Reconstruct centres or cell averages with world-space x and southward y."""
    # Subset to the finite stencil before expanding either raster axis.
    x0 = max(0, int(x[0] // PARENT_CELL_M) - origin[0] - 3)
    x1 = min(data.shape[1], int(x[-1] // PARENT_CELL_M) - origin[0] + 4)
    y0 = max(0, int(y[0] // PARENT_CELL_M) - origin[1] - 3)
    y1 = min(data.shape[0], int(y[-1] // PARENT_CELL_M) - origin[1] + 4)
    tiles = data[y0:y1, x0:x1].astype(np.float64, copy=False)
    rows = _interpolate(tiles, x, 1, origin[0] + x0, conservative)
    return _interpolate(rows, y, 0, origin[1] + y0, conservative).astype(np.float32)


class Parent:
    def __init__(self, height, precipitation, water, protected=None):
        self.height = np.asarray(height)
        self.shape = self.height.shape
        self.precipitation = np.asarray(precipitation)
        self.water = np.asarray(water)
        self.protected = (
            np.zeros(self.shape, bool)
            if protected is None
            else np.asarray(protected, bool)
        )
        if (
            len(self.shape) != 2
            or not self.height.size
            or any(
                a.shape != self.shape
                for a in (self.precipitation, self.water, self.protected)
            )
        ):
            raise ValueError("Expected registered 2D rasters")
        if (
            not np.isfinite(self.height).all()
            or not np.isfinite(self.precipitation).all()
        ):
            raise ValueError("Expected finite height and precipitation")

    def validate(self, x, y):
        if (
            x[0] < 0
            or y[0] < 0
            or x[-1] >= self.shape[1] * PARENT_CELL_M
            or y[-1] >= self.shape[0] * PARENT_CELL_M
        ):
            raise ValueError("terrain window is outside the physical atlas")

    def land_weight(self, x, y):
        # Freeze protected water and keep the transition entirely on land.
        ix = np.floor(x / PARENT_CELL_M).astype(np.int64)
        iy = np.floor(y / PARENT_CELL_M).astype(np.int64)
        weight = np.ones((len(y), len(x)), np.float32)
        for dy in (-1, 0, 1):
            row = np.clip(iy + dy, 0, self.shape[0] - 1)
            south = np.maximum(
                abs(y - (iy + dy + 0.5) * PARENT_CELL_M) - PARENT_CELL_M / 2, 0
            )[:, None]
            for dx in (-1, 0, 1):
                col = np.clip(ix + dx, 0, self.shape[1] - 1)
                blocked = self.water[row[:, None], col] != 0
                blocked |= self.protected[row[:, None], col]
                east = np.maximum(
                    abs(x - (ix + dx + 0.5) * PARENT_CELL_M) - PARENT_CELL_M / 2, 0
                )
                distance = np.clip(np.hypot(south, east) / PARENT_CELL_M, 0, 1)
                fade = distance * distance * (3 - 2 * distance)
                np.minimum(weight, np.where(blocked, fade, 1), out=weight)
        return weight
