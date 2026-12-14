"""Triangle contact and local habitat signals sampled on the G3 vertex grid."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree


@dataclass(frozen=True)
class Surface:
    origin_mm: np.ndarray
    step_mm: int
    fields: dict

    @classmethod
    def registered(cls, origin_xy_m, fields, spacing_m):
        origin = np.asarray(origin_xy_m, dtype=float) * 1000
        step = spacing_m * 1000
        if (
            origin.shape != (2,)
            or not np.all(np.isfinite(origin))
            or not np.allclose(origin, np.rint(origin), rtol=0, atol=1e-7)
        ):
            raise ValueError(
                "Cover requires a whole-millimetre two-dimensional raster origin"
            )
        if not np.isfinite(step) or step < 1 or abs(step - round(step)) > 1e-7:
            raise ValueError("Cover requires positive whole-millimetre sample spacing")
        shape = np.shape(fields["height_m"])
        if len(shape) != 2 or min(shape) < 2:
            raise ValueError(
                "Cover requires a height grid with at least two vertices on each axis"
            )
        for name in (
            "height_m",
            "soil",
            "rock",
            "soil_depth_m",
            "moisture",
            "exposed",
            "fracture",
            "bedding",
            "resistance",
        ):
            value = np.asarray(fields[name])
            if value.shape != shape or not np.all(np.isfinite(value)):
                raise ValueError(f"Invalid cover raster {name}")
        soil = np.asarray(fields["soil"])
        if soil.dtype.kind not in "iu" or np.any((soil < 0) | (soil > 2)):
            raise ValueError(
                "Invalid G3 soil ID; expected 0 bedrock, 1 colluvium, or 2 alluvium"
            )
        if "talus_m" in fields:
            talus = np.asarray(fields["talus_m"])
            if (
                talus.shape != shape
                or not np.isfinite(talus).all()
                or np.any(talus < 0)
            ):
                raise ValueError("Invalid G3 talus depth")
        names = list(map(str, fields["scenario_names"]))
        if len(names) != len(set(names)) or not {"dry_summer", "thaw"} <= set(names):
            raise ValueError("Expected unique dry_summer and thaw scenarios")
        for name in ("water_depth_m", "wetness"):
            value = np.asarray(fields[name])
            if (
                value.shape != (len(names), *shape)
                or not np.all(np.isfinite(value))
                or np.any(value < 0)
            ):
                raise ValueError(f"Invalid seasonal raster {name}")
        return cls(np.rint(origin).astype(np.int64), round(step), fields)

    @property
    def bounds_mm(self):
        count = np.asarray(self.fields["height_m"].shape[::-1]) - 1
        return np.concatenate((self.origin_mm, self.origin_mm + count * self.step_mm))

    def triangle(self, x, y):
        h, w = self.fields["height_m"].shape
        dx, dy = np.broadcast_arrays(
            np.asarray(x) - self.origin_mm[0], np.asarray(y) - self.origin_mm[1]
        )
        i = np.clip(dx // self.step_mm, 0, w - 2)
        j = np.clip(dy // self.step_mm, 0, h - 2)
        u = np.clip((dx - i * self.step_mm) / self.step_mm, 0, 1)
        v = np.clip((dy - j * self.step_mm) / self.step_mm, 0, 1)
        return i, j, u, v

    def sample(self, name, x, y, *, scenario=None):
        values = self.fields[name]
        if scenario is not None:
            values = values[scenario]
        i, j, u, v = self.triangle(x, y)
        if name in ("soil", "rock"):
            return values[j + (v >= 0.5), i + (u >= 0.5)]
        nw, se, ne, sw = (
            values[j, i],
            values[j + 1, i + 1],
            values[j, i + 1],
            values[j + 1, i],
        )
        return np.where(
            u >= v,
            nw * (1 - u) + ne * (u - v) + se * v,
            nw * (1 - v) + sw * (v - u) + se * u,
        )

    def contact(self, x, y):
        i, j, u, v = self.triangle(x, y)
        values = self.fields["height_m"].astype(np.float64, copy=False)
        nw, se, ne, sw = (
            values[j, i],
            values[j + 1, i + 1],
            values[j, i + 1],
            values[j + 1, i],
        )
        scale = 1000 / self.step_mm
        slope_east = np.where(u >= v, ne - nw, se - sw) * scale
        slope_south = np.where(u >= v, se - ne, sw - nw) * scale
        normal = np.stack((-slope_east, np.ones_like(slope_east), slope_south), axis=-1)
        normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
        return self.sample("height_m", x, y), normal


def route_tree(reference):
    paths = []
    for points in reference.get("routes", {}).values():
        path = np.asarray(points, dtype=float)
        if not path.size:
            continue
        if path.ndim != 2 or path.shape[1] != 2 or not np.isfinite(path).all():
            raise ValueError("Invalid G3 usable-route coordinates")
        if len(path) == 1:
            paths.append(path)
            continue
        for start, finish in zip(path[:-1], path[1:], strict=True):
            steps = max(1, int(np.ceil(np.linalg.norm(finish - start) / 0.2)))
            paths.append(np.linspace(start, finish, steps + 1))
    return cKDTree(np.concatenate(paths)) if paths else None


def directional_surveys(surface, x, y, wind):
    steps = 1800
    angles = np.arange(8) * (np.pi / 4)
    ox, oy = (
        np.rint(np.cos(angles) * steps).astype(int),
        np.rint(np.sin(angles) * steps).astype(int),
    )
    offsets_x, offsets_y = x[None] + ox[:, None], y[None] + oy[:, None]
    h, normal = surface.contact(x, y)
    _, neighbors = surface.contact(offsets_x, offsets_y)
    slopes = np.degrees(np.arccos(np.clip(neighbors[..., 1], -1, 1)))
    higher = surface.sample("height_m", offsets_x, offsets_y) - h
    wall = np.max(np.where(higher > 0.35, slopes, 0), axis=0)
    upwind = surface.sample("height_m", x - wind[0], y - wind[1]) - h
    shelter = np.clip(0.45 + upwind * 0.7, 0, 1)
    return h, normal, wall, shelter


def water_near(surface, x, y):
    names = list(map(str, surface.fields["scenario_names"]))
    thaw = names.index("thaw")
    dry = names.index("dry_summer")
    offsets_x = np.asarray([0, -1200, 1200, 0, 0, -2300, 2300, 0, 0])[:, None]
    offsets_y = np.asarray([0, 0, 0, -1200, 1200, 0, 0, -2300, 2300])[:, None]
    near = surface.sample("water_depth_m", x + offsets_x, y + offsets_y, scenario=thaw)
    dry_wetness = surface.sample("wetness", x, y, scenario=dry)
    thaw_wetness = surface.sample("wetness", x, y, scenario=thaw)
    return np.max(near[1:], axis=0), dry_wetness, thaw_wetness


def support_mask(surface, x, y, radius, height, normal):
    # The eight radial samples surround the actual footprint. Water is checked
    # on the same triangles that supply display and support elevations.
    angles = np.arange(9) * (np.pi / 4)
    distance = np.asarray(radius * 1000)[None, :] * (np.arange(9) != 8)[:, None]
    ox = np.rint(np.cos(angles)[:, None] * distance).astype(np.int64)
    oy = np.rint(np.sin(angles)[:, None] * distance).astype(np.int64)
    elevations = surface.sample("height_m", x + ox, y + oy)
    residual = (
        elevations
        - elevations[-1]
        + (normal[:, 0] * ox - normal[:, 2] * oy) / (1000 * normal[:, 1])
    )
    irregular = np.max(np.abs(residual), axis=0) > np.maximum(0.018, height * 0.38)
    flooded = np.zeros(len(x), bool)
    for index in range(len(surface.fields["scenario_names"])):
        flooded |= (
            np.max(
                surface.sample("water_depth_m", x + ox, y + oy, scenario=index), axis=0
            )
            > 0.006
        )
    return ~irregular & ~flooded
