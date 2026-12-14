import numpy as np
from PIL import Image
from scipy.ndimage import label, zoom

from .composition import fbm
from .relief import priority_flood

LAND, ICE = 0, 8


def hydrology_v2(h, land_all, ice, P, PET, AI, *, cell_km):
    s = 3
    h3 = zoom(h, 1 / s, order=1)
    hh, ww = h3.shape
    land3 = zoom(land_all.astype(np.float32), 1 / s, order=1)[:hh, :ww] > 0.5
    ice3 = zoom(ice.astype(np.float32), 1 / s, order=1)[:hh, :ww] > 0.5
    P3 = zoom(P, 1 / s, order=1)[:hh, :ww]
    PET3 = zoom(PET, 1 / s, order=1)[:hh, :ww]
    AI3 = zoom(AI, 1 / s, order=1)[:hh, :ww]
    cell_km2 = (s * cell_km) ** 2
    rng = np.random.default_rng(9)
    filled, flow, order, land_f, (H2, W2) = priority_flood(
        h3.astype(np.float64) + rng.uniform(0, 0.4, h3.shape), land3
    )
    runoff = np.maximum(P3 - 0.6 * PET3, 0) * 1e-6 * cell_km2  # km3 / year per cell
    runoff = np.where(ice3, 0.0, runoff)
    loss = 0.05 * np.clip(1 - AI3 / 0.5, 0, 1)  # transmission loss in arid cells
    rp = np.zeros((H2, W2))
    rp[1:-1, 1:-1] = runoff
    lp = np.zeros((H2, W2))
    lp[1:-1, 1:-1] = loss
    acc = rp.ravel().tolist()
    lossf = lp.ravel().tolist()
    for i in reversed(order):
        j = flow[i]
        if j >= 0 and land_f[j]:
            acc[j] += acc[i] * (1.0 - lossf[i])
    acc = np.array(acc).reshape(H2, W2)[1:-1, 1:-1]
    fill_depth = filled - h3
    return dict(
        h3=h3,
        land3=land3,
        ice3=ice3,
        flow=flow,
        order=order,
        land_f=land_f,
        shape=(H2, W2),
        acc=acc,
        fill_depth=fill_depth,
        s=s,
        AI3=AI3,
        cell_km2=cell_km2,
    )


def rivers_and_lakes(hy, shape, T=(80.0, 400.0, 2000.0)):
    rows, cols = shape
    H2, W2 = hy["shape"]
    hy["s"]
    hh, ww = hy["h3"].shape
    sx, sy = cols / ww, rows / hh
    acc, flow, land_f = hy["acc"], hy["flow"], hy["land_f"]
    humid = hy["AI3"] > 0.6
    arid = hy["AI3"] < 0.35
    deep = (hy["fill_depth"] > 100.0) & hy["land3"] & ~hy["ice3"]
    lake3 = deep & humid
    salt3 = (hy["fill_depth"] > 60.0) & hy["land3"] & ~hy["ice3"] & arid & (acc >= T[0])

    def to_full(mask, min_cells):
        lab, n = label(mask, structure=np.ones((3, 3)))
        sizes = np.bincount(lab.ravel())
        keep = np.isin(lab, [i for i in range(1, n + 1) if sizes[i] >= min_cells])
        return (
            np.array(
                Image.fromarray(keep.astype(np.uint8) * 255).resize(
                    (cols, rows), Image.Resampling.NEAREST
                )
            )
            > 0
        )

    lake_full, salt_full = to_full(lake3, 20), to_full(salt3, 10)
    cls = np.zeros((hh, ww), np.uint8)
    for k, thr in enumerate(T, 1):
        cls[(acc >= thr) & hy["land3"]] = k
    pad = np.zeros((H2, W2), bool)
    pad[1:-1, 1:-1] = cls > 0
    is_river = pad.ravel()
    upc = {}
    for i in np.flatnonzero(is_river):
        j = flow[int(i)]
        if j >= 0 and is_river[j]:
            upc[j] = upc.get(j, 0) + 1
    heads = [int(i) for i in np.flatnonzero(is_river) if int(i) not in upc]
    acc_pad = np.zeros((H2, W2))
    acc_pad[1:-1, 1:-1] = acc
    accf = acc_pad.ravel()
    seen, lines = set(), []
    for hd in sorted(heads, key=lambda i: -accf[i]):
        path, cur = [hd], hd
        while True:
            nxt = flow[cur]
            if nxt < 0:
                break
            path.append(nxt)
            if not land_f[nxt] or nxt in seen or not is_river[nxt]:
                break
            seen.add(nxt)
            cur = nxt
        seen.add(hd)
        pts = [(((i % W2) - 1 + 0.5) * sx, ((i // W2) - 1 + 0.5) * sy) for i in path]
        ref = path[-2] if len(path) >= 2 else path[-1]
        q = float(accf[ref])
        lines.append(
            dict(
                order=1 + int(q >= T[1]) + int(q >= T[2]),
                discharge_km3_yr=q,
                points=pts,
            )
        )
    return lake_full, salt_full, lines


def biomes(h, T, P, PET, AI, cls, lake_any, rivers_mask, slope_deg, dist_ocean_km):
    land = cls == LAND
    b = np.zeros(h.shape, np.uint8)
    alpine = (h > 1200) & (T < 4)
    (h >= 1200) & (T >= 4) & (T < 9) & (P > 450)
    # climate zones
    tundra = (T >= -12) & (T < 1)
    taiga = (T >= 1) & (T < 7) & (P >= 300)
    mixed = (T >= 7) & (T < 12) & (P >= 550)
    broad = (T >= 12) & (T < 22) & (P >= 800)
    foreststeppe = (T >= 5) & (T < 22) & (P >= 450) & (P < 800)
    steppe = (T >= 2) & (T < 24) & (P >= 250) & (P < 450)
    medit = (T >= 16) & (T < 24) & (P >= 350) & (P < 700) & (dist_ocean_km < 900)
    savanna = (T >= 18) & (P >= 600) & (P < 1200)
    monsoon = (T >= 20) & (P >= 1200) & (P < 1800)
    rainforest = (T >= 22) & (P >= 1800)
    semi = (P >= 150) & (P < 300) | ((AI >= 0.10) & (AI < 0.25))
    desert = (P < 150) | (AI < 0.10)
    sand = desert & (slope_deg < 0.9) & (h < 1500)
    meadow = (h >= 1400) & (T >= -2) & (T < 9) & (P >= 500)
    order = [  # later entries overwrite earlier ones
        (13, semi),
        (8, steppe),
        (7, foreststeppe),
        (10, savanna),
        (9, medit),
        (5, mixed),
        (6, broad),
        (4, taiga),
        (3, tundra),
        (11, monsoon),
        (12, rainforest),
        (14, desert),
        (15, sand),
        (18, meadow),
        (2, alpine),
    ]
    for bid, m in order:
        b[m & land] = bid
    b[land & (b == 0)] = 8
    swamp = (
        land
        & (slope_deg < 0.12)
        & (P >= 700)
        & (T > 0)
        & (h < 300)
        & (rivers_mask | lake_any)
    )
    b[swamp] = 16
    mangrove = land & (T >= 24) & (P >= 1500) & (h < 60) & (dist_ocean_km < 60)
    b[mangrove] = 17
    b[(cls == ICE) | (land & (T < -12))] = 1
    return b


def warp_rivers(rivers, shape, *, seed, amp_px=3.6):
    """Cartographic meanders: every river point is displaced by one smooth vector field of the position, so confluences stay joined
    while the long straight runs that a D8 routing leaves on gentle slopes get bends of about 20 km every ~150 km."""
    rows, cols = shape
    rng = np.random.default_rng(seed + 55)
    wx = amp_px * fbm(rng, cols, rows, 2, 0.006)
    wy = amp_px * fbm(rng, cols, rows, 2, 0.006)
    out = []
    for r in rivers:
        pts = []
        for x, y in r["points"]:
            xi, yi = int(np.clip(x, 0, cols - 1)), int(np.clip(y, 0, rows - 1))
            pts.append((x + wx[yi, xi], y + wy[yi, xi]))
        out.append({**r, "points": pts})
    return out
