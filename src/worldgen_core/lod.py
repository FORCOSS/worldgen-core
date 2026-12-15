"""Nested overview meshes in physical metres, independent of display scale."""

import numpy as np

from .grid import PARENT_CELL_M, Parent, interpolate
from .structure import Structure, bedrock


def height_scale(samples, span, exaggeration=1.0, cell_m=PARENT_CELL_M):
    """Scene units per metre for a row of equally spaced vertex samples."""
    if (
        samples < 2
        or min(span, exaggeration, cell_m) <= 0
        or not np.isfinite([span, exaggeration, cell_m]).all()
    ):
        raise ValueError("Invalid mesh scale")
    return span * exaggeration / ((samples - 1) * cell_m)


def overview(world, level, *, window=None):
    """Return a registered height patch at 6, 3 or 1.5 km.

    Window coordinates are inclusive parent sample indices (x0, y0, x1, y1).
    The structural residual is measured relative to its interpolated coarse
    samples. It therefore approaches zero at every parent centre.
    """
    if level not in (0, 1, 2):
        raise ValueError("Expected detail level 0, 1 or 2")
    rows, cols = world.height_m.shape
    x0, y0, x1, y1 = window if window is not None else (0, 0, cols - 1, rows - 1)
    if not (0 <= x0 < x1 < cols and 0 <= y0 < y1 < rows):
        raise ValueError("Invalid inclusive overview window")
    base = world.height_m[y0 : y1 + 1, x0 : x1 + 1]
    if level == 0:
        return base.copy()
    step = 2**level
    if (x1 - x0) * step > 2048 or (y1 - y0) * step > 2048:
        raise ValueError("Request a smaller overview window")
    parent = Parent(world.height_m, world.precipitation_mm, world.water)

    def axis(a, b, stride):
        return (np.arange(a * stride, b * stride + 1) / stride + 0.5) * PARENT_CELL_M

    x, y = axis(x0, x1, step), axis(y0, y1, step)
    context = Structure(parent, x, y, world.structure)
    ix, iy = max(0, x0 - 3), max(0, y0 - 3)
    cx, cy = axis(ix, min(cols - 1, x1 + 3), 1), axis(iy, min(rows - 1, y1 + 3), 1)

    def residual(x, y):
        return bedrock(parent, context, x, y, materials=False)

    coarse = np.vstack([residual(cx, cy[j : j + 64]) for j in range(0, len(cy), 64)])
    result = np.empty((len(y), len(x)), np.float32)
    for j in range(0, len(y), 64):
        v = y[j : j + 64]
        z = interpolate(parent.height, x, v)
        detail = residual(x, v) - interpolate(coarse, x, v, origin=(ix, iy))
        # Lock the zero contour of the two parent triangles at shorelines.
        u = (x / PARENT_CELL_M - 0.5)[None, :]
        t = (v / PARENT_CELL_M - 0.5)[:, None]
        col = np.minimum(u.astype(int), cols - 2)
        row = np.minimum(t.astype(int), rows - 2)
        dx, dy = u - col, t - row
        a, b, c, d = (
            parent.height[row + r, col + s] for r, s in ((0, 0), (0, 1), (1, 0), (1, 1))
        )
        tri = np.where(
            dx + dy <= 1,
            a + (b - a) * dx + (c - a) * dy,
            d + (c - d) * (1 - dx) + (b - d) * (1 - dy),
        )
        fade = np.clip(tri / 250.0, 0, 1)
        result[j : j + len(v)] = np.where(
            tri > 0, np.maximum(0.001, tri + fade * (z + detail - tri)), tri
        )
    result[::step, ::step] = base
    return result
