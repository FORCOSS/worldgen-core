"""Independent integer lattice streams for the local ecology recipe."""

import numpy as np


ALGORITHM = "g3-local-cover-2"
DEFAULT_SEED = 0
MASK = (1 << 64) - 1


def mix(value):
    value = np.asarray(value, dtype=np.uint64)
    with np.errstate(over="ignore"):
        value = (value ^ (value >> 30)) * np.uint64(0xBF58476D1CE4E5B9)
        value = (value ^ (value >> 27)) * np.uint64(0x94D049BB133111EB)
    return value ^ (value >> 31)


def key(x, y, seed, stream):
    domain = np.uint64((seed ^ (stream * 0xD6E8FEB86659FD93)) & MASK)
    x = np.asarray(x, dtype=np.int64).view(np.uint64)
    y = np.asarray(y, dtype=np.int64).view(np.uint64)
    with np.errstate(over="ignore"):
        return mix(
            x * np.uint64(0x9E3779B97F4A7C15)
            ^ y * np.uint64(0xA24BAED4963EE407)
            ^ domain
        )


def uniform(value, salt):
    return (mix(value ^ np.uint64((salt * 0x9E3779B97F4A7C15) & MASK)) >> 11) * (
        1 / (1 << 53)
    )


def coherent(x, y, wavelength, seed, stream):
    i, u = np.divmod(x, wavelength)
    j, v = np.divmod(y, wavelength)
    u, v = u / wavelength, v / wavelength
    u, v = u * u * (3 - 2 * u), v * v * (3 - 2 * v)
    nw = uniform(key(i, j, seed, stream), 1)
    ne = uniform(key(i + 1, j, seed, stream), 1)
    sw = uniform(key(i, j + 1, seed, stream), 1)
    se = uniform(key(i + 1, j + 1, seed, stream), 1)
    return (nw * (1 - u) + ne * u) * (1 - v) + (sw * (1 - u) + se * u) * v


def lattice(bounds, pitch, seed, kind):
    lo_x, lo_y, hi_x, hi_y = bounds // pitch
    rows, cols = np.meshgrid(
        np.arange(lo_y, hi_y + 1), np.arange(lo_x, hi_x + 1), indexing="ij"
    )
    i, j = cols.ravel(), rows.ravel()
    ids = key(i, j, seed, kind)
    dx = np.rint((uniform(ids, 2) * 0.46 + 0.27) * pitch).astype(np.int64)
    dy = np.rint((uniform(ids, 3) * 0.46 + 0.27) * pitch).astype(np.int64)
    return i * pitch + dx, j * pitch + dy, ids


def prevailing_wind(seed):
    angle = 2 * np.pi * uniform(key(0, 0, seed, 29), 1)
    return tuple(
        np.rint(2200 * np.array([np.cos(angle), np.sin(angle)])).astype(np.int64)
    )
