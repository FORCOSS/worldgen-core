"""Rebuild relief from authored masks without changing a published coastline."""

import numpy as np
from scipy.ndimage import zoom

from .grid import PARENT_CELL_M
from .mountains import shape_valleys
from .relief import erode, heights_v2, mountain_detail, plain_floor, plain_tilt


def build_relief(
    elevation,
    land,
    ice,
    spines,
    *,
    seed,
    baseline=None,
    protected=None,
    before_detail=None,
):
    """Run the same pipeline on a custom rectangular layout or a public island.

    elevation gives normalized bathymetry. land includes ice. An optional
    callback edits named passes in place before fine ridges are applied.
    When baseline is supplied, all sea, ice and protected heights come from it.
    """
    if (
        np.ndim(land) != 2
        or np.shape(ice) != land.shape
        or np.shape(elevation) != land.shape
    ):
        raise ValueError("Expected registered terrain inputs")
    if land.dtype != bool or ice.dtype != bool or np.any(ice & ~land):
        raise ValueError("Expected boolean land and ice masks with ice on land")
    if protected is not None and (
        baseline is None or np.shape(protected) != land.shape
    ):
        raise ValueError("Protected terrain needs a baseline and a matching mask")
    if baseline is not None and (
        np.shape(baseline) != land.shape or not np.isfinite(baseline).all()
    ):
        raise ValueError("Invalid baseline")
    params = dict(seed=seed, cell_km=PARENT_CELL_M / 1000)
    floor = plain_floor(land, **params)
    empty = np.zeros_like(land)
    height, _ = heights_v2(
        elevation,
        land & ~ice,
        ice,
        land,
        empty,
        empty,
        spines,
        **params,
        plain_floor=floor,
        tilt=plain_tilt(land, **params),
        neg_noise_scale=0.35,
        fast=True,
        profile="crest",
    )
    if before_detail is not None:
        before_detail(height)
    height = mountain_detail(height, land, ice, seed=seed)
    locked = ~land | ice
    if protected is not None:
        locked |= protected
    if baseline is not None:
        height[locked] = baseline[locked]
    # Preserve the broad stream-power pass and then refine the entire parent grid.
    h2 = zoom(height, 0.5, order=1)
    l2 = zoom(land.astype(np.float32), 0.5, order=1) > 0.5
    i2 = zoom(ice.astype(np.float32), 0.5, order=1) > 0.5
    delta = np.maximum(
        erode(h2, l2, i2, iters=6, k=0.0105), -0.6 * np.maximum(h2 - 5, 0)
    )
    correction = zoom(delta, np.divide(land.shape, h2.shape), order=1)
    height = np.where(locked, height, np.maximum(height + correction, floor)).astype(
        np.float32
    )
    return shape_valleys(height, land, ice, cell_m=PARENT_CELL_M, protected=locked)
