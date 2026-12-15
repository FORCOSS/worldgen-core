import heapq

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates

from .composition import fbm, smoothstep
from .mountains import ridge_weight


def priority_flood(dem, land):
    h, w = dem.shape
    H2, W2 = h + 2, w + 2
    dem_p = np.full((H2, W2), -1e9)
    dem_p[1:-1, 1:-1] = dem
    land_p = np.zeros((H2, W2), bool)
    land_p[1:-1, 1:-1] = land
    n = H2 * W2
    dem_f = dem_p.ravel().tolist()
    land_f = land_p.ravel()
    visited = bytearray(n)
    flow = [-1] * n
    offs = (-1, 1, -W2, W2, -W2 - 1, -W2 + 1, W2 - 1, W2 + 1)
    idx_land = np.flatnonzero(land_f)
    has_ocean = np.zeros(len(idx_land), bool)
    for off in offs:
        has_ocean |= ~land_f[idx_land + off]
    for i in np.flatnonzero(~land_f):
        visited[i] = 1
    heap = []
    for i in idx_land[has_ocean]:
        i = int(i)
        visited[i] = 1
        for off in offs:
            if not land_f[i + off]:
                flow[i] = i + off
                break
        heap.append((dem_f[i], i))
    heapq.heapify(heap)
    order = []
    eps = 1e-3
    pop, push = heapq.heappop, heapq.heappush
    while heap:
        e, i = pop(heap)
        order.append(i)
        for off in offs:
            j = i + off
            if not visited[j]:
                visited[j] = 1
                dem_f[j] = max(dem_f[j], e + eps)
                flow[j] = i
                push(heap, (dem_f[j], j))
    return np.array(dem_f).reshape(H2, W2)[1:-1, 1:-1], flow, order, land_f, (H2, W2)


def smooth_line(pts, k=2):
    a = np.array(pts)
    if len(a) < 2 * k + 2:
        return a
    out = a.copy()
    for i in range(k, len(a) - k):
        out[i] = a[i - k : i + k + 1].mean(axis=0)
    return out


def poly_dist(pts, h, w, xw=None, yw=None):
    x = ((np.arange(w) + 0.5) / h).astype(np.float32)[None, :] if xw is None else xw
    y = ((np.arange(h) + 0.5) / h).astype(np.float32)[:, None] if yw is None else yw
    best = np.full((h, w), np.inf, np.float32)
    tg = np.zeros((h, w), np.float32)
    seg = [np.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts, pts[1:])]
    total, cum = sum(seg), 0.0
    for (a, b), L in zip(zip(pts, pts[1:]), seg):
        dx, dy = b[0] - a[0], b[1] - a[1]
        t = np.clip(((x - a[0]) * dx + (y - a[1]) * dy) / (L * L), 0, 1)
        d = np.hypot(x - (a[0] + t * dx), y - (a[1] + t * dy))
        better = d < best
        best = np.where(better, d, best)
        tg = np.where(better, (cum + t * L) / total, tg)
        cum += L
    return best, tg


def heights_v2(
    elevation,
    land_only,
    ice,
    land_all,
    deep_mask,
    trench_mask,
    seeds,
    *,
    seed,
    cell_km,
    plain_floor=None,
    tilt=None,
    neg_noise_scale=1.0,
    fast=False,
    profile="gauss",
):
    rows, cols = land_only.shape
    world_km = cell_km * rows
    e = np.asarray(elevation, dtype=np.float32)
    rng = np.random.default_rng(seed + 12)
    din = distance_transform_edt(land_all) * cell_km
    broad = fbm(rng, cols, rows, 4, 0.05)
    fine = fbm(rng, cols, rows, 4, 0.012)
    slope_term = (
        0.22 * np.clip(din, 0, 2500) if tilt is None else tilt
    )  # v0.3 passes a smoothed, warped tilt: the pure distance transform made grid-aligned rivers
    noise = (150.0 * broad + 50.0 * fine) * smoothstep(0, 300, din)
    if (
        neg_noise_scale != 1.0
    ):  # v0.3: big negative blobs sank whole basins to the floor (a flat plain, straight rivers)
        noise = np.where(noise < 0, neg_noise_scale * noise, noise)
    h = 120.0 + slope_term + noise
    rid = ridge_weight(fbm(rng, cols, rows, 5, 0.03))
    gx = ((np.arange(cols) + 0.5) / rows).astype(np.float32)[None, :]
    gy = ((np.arange(rows) + 0.5) / rows).astype(np.float32)[:, None]
    xw = gx + 0.018 * fbm(
        rng, cols, rows, 3, 0.09
    )  # wavy spines: about 220 km displacement
    yw = gy + 0.018 * fbm(rng, cols, rows, 3, 0.09)
    rough = fbm(rng, cols, rows, 4, 0.02)
    report = []
    for rg in seeds["ranges"]:
        if fast:  # v0.4: work on the bounding box of the range (many spurs and peaks)
            px_ = [p[0] * rows for p in rg["points"]]
            py_ = [p[1] * rows for p in rg["points"]]
            mg = int(3.4 * rg["half_width_km"] * 1.4 / cell_km + 0.09 * rows)
            x0, x1 = max(0, int(min(px_)) - mg), min(cols, int(max(px_)) + mg)
            y0, y1 = max(0, int(min(py_)) - mg), min(rows, int(max(py_)) + mg)
            sl = (slice(y0, y1), slice(x0, x1))
        else:
            sl = (slice(None), slice(None))
        d, t = poly_dist(rg["points"], h[sl].shape[0], h[sl].shape[1], xw[sl], yw[sl])
        rr = np.random.default_rng(sum(map(ord, rg["id"])))
        knots = rr.uniform(-1, 1, 20)
        wk = rr.uniform(-1, 1, 12)
        w = (
            rg["half_width_km"]
            / world_km
            * (1 + 0.35 * np.interp(t, np.linspace(0, 1, 12), wk))
        )
        peak = rg["peak_m"] * (
            1 + max(rg["variation"], 0.35) * np.interp(t, np.linspace(0, 1, 20), knots)
        )
        if (
            profile == "crest"
        ):  # v0.4: a narrow crest on broad foothills instead of one wide bell
            weight = (
                0.48 * np.exp(-((d / (0.45 * w)) ** 2))
                + 0.52 * np.exp(-((d / (1.05 * w)) ** 2))
            ).astype(np.float32)
        else:
            weight = np.exp(-((d / w) ** 2)).astype(np.float32)
        h[sl] += (
            weight * peak * (0.82 + 0.22 * rough[sl]) + 0.30 * peak * rid[sl] * weight
        )
        report.append(
            (
                rg["id"],
                float(
                    np.mean(
                        [
                            land_only[int(y * rows), int(x * rows)]
                            for x, y in rg["points"]
                        ]
                    )
                ),
            )
        )
    for pl in seeds["plateaus"]:
        ((np.arange(cols) + 0.5) / rows)[None, :]
        ((np.arange(rows) + 0.5) / rows)[:, None]
        dist_km = (
            np.hypot(xw - pl["center"][0], yw - pl["center"][1])
            * world_km
            * (1 + 0.22 * rough)
        )
        p = 1 - smoothstep(pl["radius_km"] * 0.6, pl["radius_km"] * 1.2, dist_km)
        h = h * (1 - p) + (pl["elevation_m"] + 40.0 * fine) * p
    h = (
        np.clip(h, 2.0, None) if plain_floor is None else np.maximum(h, plain_floor)
    )  # v0.3 passes a noisy floor: a flat 2 m plain gave straight diagonal rivers
    h = np.where(
        h > 5000, 5000 + 3000 * np.tanh((h - 5000) / 3000), h
    )  # soft cap: peaks of overlapping ranges stay below ~8 km
    ocean_depth = np.clip((-e - 0.03) / 0.90, 0, 1)
    ocean = -20.0 - 5500.0 * ocean_depth**0.9
    ocean[deep_mask] = np.minimum(ocean[deep_mask], -2500.0)
    ocean[trench_mask] = np.minimum(ocean[trench_mask], -2000.0)
    h = np.where(land_all, h, np.minimum(ocean, -5.0))
    din_ice = distance_transform_edt(ice) * cell_km
    h = np.where(ice, np.maximum(h, 350.0 + 2200.0 * np.clip(din_ice / 500.0, 0, 1)), h)
    return h.astype(np.float32), report


def plain_floor(land_all, *, seed, cell_km):
    """Lowest height of any land pixel. A flat floor (v0.2: 2 m plus a linear function of the distance to the coast) made
    the water routing follow the 45 degree diagonals of the distance transform, with a ridge along its medial axis."""
    rows, cols = land_all.shape
    din = distance_transform_edt(land_all) * cell_km
    dins = gaussian_filter(
        din, 20
    )  # 120 km blur removes the creases of the distance transform
    n = np.clip(fbm(np.random.default_rng(seed + 31), cols, rows, 3, 0.03), -2.5, 2.5)
    wobble = (
        np.clip(0.5 + 0.25 * n, 0.0, None) * 28.0 * smoothstep(0, 200, din)
    )  # up to +30 m, wavelength ~ 400 km: rivers bend around it
    return (2.0 + 0.03 * dins + wobble).astype(np.float32)


def plain_tilt(land_all, *, seed, cell_km):
    """Height of the plains above the sea: 0.22 m per km of distance to the coast, but with the distance blurred over ~150 km
    (no sharp ridge along the medial axis) and sampled through a smooth warp (rivers bend instead of running along straight diagonals)."""
    rows, cols = land_all.shape
    din = distance_transform_edt(land_all) * cell_km
    dins = gaussian_filter(din, 25)
    rng = np.random.default_rng(seed + 33)
    wx, wy = 26.0 * fbm(rng, cols, rows, 3, 0.03), 26.0 * fbm(rng, cols, rows, 3, 0.03)
    yy, xx = np.mgrid[0:rows, 0:cols].astype(np.float32)
    warped = map_coordinates(
        dins,
        [np.clip(yy + wy, 0, rows - 1), np.clip(xx + wx, 0, cols - 1)],
        order=1,
        mode="nearest",
    )
    meander = (
        22.0
        * fbm(np.random.default_rng(seed + 34), cols, rows, 3, 0.008)
        * smoothstep(0, 300, din)
    )  # +-22 m undulations, wavelength ~ 100 km: rivers meander around them
    return (0.22 * np.clip(warped, 0, 2500) + meander).astype(np.float32)


def ridged(rng, shape, octaves=5, s0=0.014):
    """Ridged multifractal in [0, 1]: sharp crests where the noise crosses zero, each octave weighted by the previous one."""
    rows, cols = shape
    out = np.zeros((rows, cols), np.float32)
    amp, prev = 1.0, np.ones((rows, cols), np.float32)
    for i in range(octaves):
        sigma = max(1.0, s0 * rows / (2**i))
        n = gaussian_filter(rng.standard_normal((rows, cols)).astype(np.float32), sigma)
        n /= n.std() + 1e-9
        r = (1.0 - np.minimum(np.abs(n) * 0.9, 1.0)) ** 2
        out += amp * r * prev
        prev = np.clip(r * 1.6, 0.25, 1.0)
        amp *= 0.52
    lo, hi = np.percentile(out, [2, 98])
    return np.clip((out - lo) / (hi - lo), 0, 1)


def mountain_detail(h, land_all, ice, *, seed):
    """Ridged detail on everything above ~1 km, so that crests and valleys read at full resolution."""
    rng = np.random.default_rng(seed + 203)
    R = ridged(rng, h.shape)
    m = smoothstep(800, 2400, h) * (land_all & ~ice)
    gain = (
        0.42 * m * (R - 0.42)
    )  # crests up to +36 %, valleys down to -26 % of the local height
    h2 = h * (1.0 + gain)
    h2 = np.where(
        h2 > 5000, 5000 + 3000 * np.tanh((h2 - 5000) / 3000), h2
    )  # same soft cap as before: no peak above ~8 km
    return np.where(land_all & ~ice, h2, h).astype(np.float32)


def erode(h3, land3, ice3, iters=6, k=0.007):
    h = h3.astype(np.float64).copy()
    rng = np.random.default_rng(5)
    for it in range(iters):
        dem = h + rng.uniform(0, 0.4, h.shape)
        _, flow, order, land_f, (H2, W2) = priority_flood(dem, land3)
        rp = np.zeros((H2, W2))
        rp[1:-1, 1:-1] = np.where(ice3, 0.0, 1.0)
        acc = rp.ravel().tolist()
        for i in reversed(order):
            j = flow[i]
            if j >= 0 and land_f[j]:
                acc[j] += acc[i]
        hp = np.zeros((H2, W2))
        hp[1:-1, 1:-1] = h
        hf = hp.ravel().tolist()
        new = hf[:]
        for i in order:
            r = flow[i]
            d = 1.0 if abs(r - i) in (1, W2) else 1.4142
            F = min(k * (acc[i] ** 0.5) / d, 0.30)
            new[i] = (hf[i] + F * new[r]) / (1.0 + F)
        h = np.where(land3, np.array(new).reshape(H2, W2)[1:-1, 1:-1], h3)

    return np.clip(h - h3, -900.0, 50.0)
