import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, label


def fbm(rng, w, h, octaves, s0, persistence=0.55):
    """Sum of gaussian-filtered white noise; s0 is the coarsest sigma as a fraction of the height."""
    out = np.zeros((h, w))
    amp = 1.0
    norm = 0.0
    for i in range(octaves):
        sigma = max(0.8, s0 * h / (2**i))
        n = gaussian_filter(rng.standard_normal((h, w)), sigma, mode="reflect")
        n /= n.std() + 1e-9
        out += amp * n
        norm += amp * amp
        amp *= persistence
    return out / np.sqrt(norm)


def blob(x, y, cx, cy, rx, ry, ang):
    dx, dy = x - cx, y - cy
    c, s = np.cos(ang), np.sin(ang)
    a = (dx * c + dy * s) / rx
    b = (-dx * s + dy * c) / ry
    return np.exp(-(a * a + b * b))


def smoothstep(a, b, v):
    t = np.clip((v - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def land_field(v, w, h):
    rng = np.random.default_rng(v.seed)
    yy, xx = np.mgrid[0:h, 0:w]
    x = (xx + 0.5) / h
    y = (yy + 0.5) / h
    amp = 0.07 * v.roughness
    xw = x + amp * fbm(rng, w, h, 3, 0.30)
    yw = y + amp * fbm(rng, w, h, 3, 0.30)

    f = np.zeros((h, w))
    for cx, cy, rx, ry, ang, wt in v.blobs:
        f += wt * blob(xw, yw, cx, cy, rx, ry, np.deg2rad(ang))

    for cx, cy, radius, width, wt, gaps in v.rings:
        r = np.hypot(xw - cx, yw - cy)
        theta = np.degrees(np.arctan2(yw - cy, xw - cx))
        ring = wt * np.exp(-(((r - radius) / width) ** 2))
        for g in gaps:
            d = np.abs((theta - g + 180) % 360 - 180)
            ring *= 1 - 0.95 * np.exp(-((d / 14) ** 2))
        f += ring

    for pts, width, strength in v.cuts:
        mask = np.zeros((h, w), dtype=bool)
        for (ax, ay), (bx, by) in zip(pts, pts[1:] or pts):
            for t in np.linspace(0, 1, 400):
                px, py = ax + (bx - ax) * t, ay + (by - ay) * t
                mask[
                    min(h - 1, max(0, int(py * h))), min(w - 1, max(0, int(px * h)))
                ] = True
        if len(pts) == 1:
            mask[min(h - 1, int(pts[0][1] * h)), min(w - 1, int(pts[0][0] * h))] = True
        d = distance_transform_edt(~mask) / h
        f -= strength * np.exp(-((d / width) ** 2))

    f += 0.20 * v.roughness * fbm(rng, w, h, 6, 0.12)
    if not v.bleed:
        edge = np.minimum.reduce([x, w / h - x, y, 1 - y])
        f -= 1.0 * np.clip((0.07 - edge) / 0.07, 0, 1)
    return f - 0.5, rng


def clean_land(land, min_island=0.0006, min_lake=0.0004):
    """Drop pixel specks: tiny islands and tiny inland puddles."""
    total = land.size
    lab, n = label(land)
    sizes = np.bincount(lab.ravel())
    for i in range(1, n + 1):
        if sizes[i] < min_island * total:
            land[lab == i] = False
    lab, n = label(~land)
    sizes = np.bincount(lab.ravel())
    border = set(lab[0, :]) | set(lab[-1, :]) | set(lab[:, 0]) | set(lab[:, -1])
    for i in range(1, n + 1):
        if i not in border and sizes[i] < min_lake * total:
            land[lab == i] = True
    return land


def relief(land, rng, w, h):
    din = distance_transform_edt(land) / (0.5 * h)
    dout = distance_transform_edt(~land) / (0.5 * h)
    ridged = (1 - np.abs(fbm(rng, w, h, 5, 0.10))) ** 3
    belt = smoothstep(-0.3, 0.9, fbm(rng, w, h, 2, 0.35))
    detail = fbm(rng, w, h, 4, 0.03)
    elev = (
        0.16 * np.clip(din * 3, 0, 1)
        + 0.66 * ridged * belt * np.clip(din * 4, 0, 1)
        + 0.05 * detail
    )
    depth = gaussian_filter(1 - np.exp(-dout * 3.0), 0.03 * h)
    shelf = np.clip(dout / 0.05, 0, 1)
    return np.where(
        land, 0.04 + np.clip(elev, 0, 1), -0.03 - 0.14 * shelf - 0.70 * depth
    )
