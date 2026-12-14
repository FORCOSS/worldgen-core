import numpy as np
from scipy.ndimage import map_coordinates, zoom

from .composition import fbm


def capacity(T):
    return np.exp(0.065 * (np.clip(T, -25, 35) - 15.0))


def sea_level_temperature(X, Y, patch, aspect):
    """T6: a north-south frame (cold north, hot south) with large temperature anomalies, plus cooling toward the map frame."""
    Tsl = -2.0 + 44.0 * Y + 6.0 * patch
    edge = np.minimum(np.minimum(X, aspect - X), np.minimum(Y, 1 - Y))
    return Tsl - 24.0 * np.exp(-edge / 0.07)


CLIMATE = dict(
    wind=(0.45, 0.89),
    monsoon_wind=(-0.25, -0.97),
    monsoon_weight=0.20,
    base=0.016,
    oro=0.0004,
    recycle=0.006,
    pickup=0.25,
    dry_y=0.70,
    dry_depth=0.88,
    dry_width=0.13,
    wet_south=1.2,
    wet_north=0.50,
    noise=0.6,
)


def climate(h, land_all, ice, prm=None, *, seed):
    rows, cols = h.shape
    prm = {**CLIMATE, **(prm or {})}
    s = 6
    h6 = zoom(h, 1 / s, order=1)
    gh, gw = h6.shape
    land6 = zoom(land_all.astype(np.float32), 1 / s, order=1)[:gh, :gw] > 0.5
    ice6 = zoom(ice.astype(np.float32), 1 / s, order=1)[:gh, :gw] > 0.5
    xs = (np.arange(gw) + 0.5) * s / rows
    ys = (np.arange(gh) + 0.5) * s / rows
    X, Y = np.meshgrid(xs, ys)
    patch_small = (
        np.clip(fbm(np.random.default_rng(seed + 7), gw, gh, 3, 0.35), -2, 2) / 2
    )
    T6 = (
        sea_level_temperature(X, Y, patch_small, cols / rows)
        - 6.5 * np.maximum(h6, 0) / 1000.0
    )
    cap = capacity(T6)
    yy, xx = np.mgrid[0:gh, 0:gw].astype(np.float32)
    hp = np.maximum(h6, 0)
    ocean = ~land6 & ~ice6
    solid = land6 | ice6

    def season_rain(wind):
        u, v = wind
        norm = np.hypot(u, v)
        u, v = u / norm, v / norm
        ux, uy = xx - u, yy - v
        dh = np.maximum(hp - map_coordinates(hp, [uy, ux], order=1, mode="nearest"), 0)
        m = cap * 0.3
        P = np.zeros_like(m)
        steps = int(1.2 * gh / max(abs(v), 0.3))
        for step in range(steps):
            m = map_coordinates(m, [uy, ux], order=1, mode="nearest")
            m = np.where(ocean, np.minimum(m + prm["pickup"] * cap, cap), m)
            m = np.where(
                land6 & (T6 > 0), m + prm["recycle"] * cap, m
            )  # evapotranspiration over warm land recycles moisture
            p = np.where(
                solid,
                prm["base"] * m + prm["oro"] * dh * m + np.maximum(m - cap, 0),
                np.maximum(m - cap, 0),
            )
            p = np.minimum(p, m)
            m = m - p
            if step > steps * 0.4:
                P += p
        return P

    w_m = prm["monsoon_weight"]
    P = (1 - w_m) * season_rain(prm["wind"]) + w_m * season_rain(prm["monsoon_wind"])
    rain_noise = (
        np.clip(fbm(np.random.default_rng(seed + 8), gw, gh, 3, 0.30), -2, 2) / 2
    )
    # latitude bands of the familiar north-south frame (T6): a dry subtropical belt, a wet southern coast, a wet temperate belt in the north
    g = (
        1
        - prm["dry_depth"] * np.exp(-(((Y - prm["dry_y"]) / prm["dry_width"]) ** 2))
        + prm["wet_south"] * np.exp(-(((Y - 0.90) / 0.07) ** 2))
        + prm["wet_north"] * np.exp(-(((Y - 0.30) / 0.08) ** 2))
    )
    P = (
        P * np.maximum(g, 0.1) * np.exp(prm["noise"] * rain_noise)
    )  # plus regional wet and dry patches (local weather)
    selected = P[land6 & ~ice6]
    if not selected.size or not np.isfinite(selected).all() or np.median(selected) <= 0:
        raise ValueError("Climate requires non-frozen land and positive rainfall")
    land_median = np.median(selected)
    P6 = P * (650.0 / land_median)
    P_full = zoom(P6, (rows / gh, cols / gw), order=1)
    P_full = np.clip(P_full[:rows, :cols], 0, 6000).astype(np.float32)
    # temperature at full resolution
    gx = ((np.arange(cols) + 0.5) / rows)[None, :]
    gy = ((np.arange(rows) + 0.5) / rows)[:, None]
    patch_up = zoom(patch_small, (rows / gh, cols / gw), order=1)[:rows, :cols]
    T_full = (
        sea_level_temperature(gx, gy, patch_up, cols / rows)
        - 6.5 * np.maximum(h, 0) / 1000.0
    ).astype(np.float32)
    return T_full, P_full
