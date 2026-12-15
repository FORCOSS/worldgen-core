"""Physical relief operations for both the atlas and the public layout."""

import numpy as np
from scipy.ndimage import gaussian_filter


def ridge_weight(noise):
    """The input is standardised, not bounded. Outliers contribute zero uplift."""
    return np.maximum(1.0 - np.abs(noise), 0.0) ** 3


def hillslope_transport(height, active, *, cell_m=6000.0, passes=6):
    """Conservative relaxation across steep faces on a coarse DEM.

    The threshold is a *mean* slope across a map cell, not a local rock angle.
    Move equal and opposite amounts across edges, using simultaneous updates.
    Frozen ground and masked cells exchange no mass.
    """
    if not np.isfinite(cell_m) or cell_m <= 0 or passes < 0:
        raise ValueError("Invalid spacing or iteration count")
    z = np.asarray(height, dtype=np.float64).copy()
    active = np.asarray(active, dtype=bool)
    if z.ndim != 2 or active.shape != z.shape or not np.isfinite(z).all():
        raise ValueError("Expected registered finite terrain and mask")
    edges = []
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        a = np.s_[: (z.shape[0] - dy), max(0, -dx) : z.shape[1] - max(0, dx)]
        b = np.s_[dy:, max(0, dx) : z.shape[1] - max(0, -dx)]
        length = np.hypot(dx, dy)
        edges.append((a, b, active[a] & active[b], length))
    for _ in range(passes):
        change = np.zeros_like(z)
        for a, b, open_edge, length in edges:
            gradient = z[a] - z[b]
            excess = np.maximum(np.abs(gradient) - 0.073 * cell_m * length, 0)
            flux = 0.105 * np.sign(gradient) * excess * open_edge / (length * length)
            change[a] -= flux
            change[b] += flux
        z += change
    return z


def shape_valleys(height, land, ice, *, cell_m=6000.0, protected=None):
    """Resolve narrow catchments after the broad, half-resolution stream pass."""
    from .relief import priority_flood

    z = np.asarray(height, dtype=np.float64)
    active = np.asarray(land, bool) & ~np.asarray(ice, bool)
    if protected is not None:
        active &= ~np.asarray(protected, bool)
    z = hillslope_transport(z, active, cell_m=cell_m, passes=4)
    if not active.any():
        return np.asarray(height).copy()
    _, receiver, order, wet_land, shape = priority_flood(z, active)
    flow = np.asarray(receiver, np.int32)
    count = np.zeros(flow.size, np.int32)
    count[order] = 1
    for i in reversed(order):
        count[receiver[i]] += count[i]
    # Incision depends on actual downhill grade and contributing area.
    # No lowering in filled sinks or against protected boundaries.
    src = np.asarray(order, dtype=np.int32)
    dst = flow[src]
    hp = np.pad(z, 1).ravel()
    length = np.where(np.isin(abs(dst - src), [1, shape[1]]), 1.0, np.sqrt(2.0))
    fall = np.maximum(hp[src] - hp[dst], 0) / length
    strength = np.minimum(0.045 * np.sqrt(count[src]), 0.38)
    cut = np.zeros(flow.size, np.float64)
    cut[src] = np.minimum(fall * strength, cell_m * 0.035) * wet_land[dst]
    cut = cut.reshape(shape)[1:-1, 1:-1]
    # A small shoulder removes the hard raster edge of the incised valley.
    cut = 0.72 * cut + 0.28 * gaussian_filter(cut, 0.85)
    terminals = np.zeros(flow.size, bool)
    terminals[src] = ~wet_land[dst]
    cut[terminals.reshape(shape)[1:-1, 1:-1]] = 0
    z -= np.where(active, np.minimum(cut, np.maximum(z - 2, 0) * 0.35), 0)
    z = hillslope_transport(z, active, cell_m=cell_m, passes=2)
    return np.where(active, z, height).astype(np.float32)
