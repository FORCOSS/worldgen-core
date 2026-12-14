"""Public island recipe for the physical atlas kernels. All lengths are metric."""

from dataclasses import dataclass
from hashlib import sha256

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_dilation, binary_opening, distance_transform_edt, zoom

from .climate import climate
from .composition import clean_land, land_field, relief
from .grid import PARENT_CELL_M, Parent
from .hydrology import biomes, hydrology_v2, rivers_and_lakes, warp_rivers
from .relief import (
    erode,
    heights_v2,
    mountain_detail,
    plain_floor,
    plain_tilt,
    smooth_line,
)
from .structure import StructureSpec
from .terrain import sample_window


@dataclass(frozen=True)
class Layout:
    """Normalized control shapes, expressed in map heights. No authored game map."""

    seed: int
    roughness: float = 0.44
    blobs: tuple = (
        (0.48, 0.46, 0.41, 0.275, -7, 1.33),
        (0.68, 0.53, 0.18, 0.17, 16, 0.47),
        (0.26, 0.55, 0.18, 0.185, 4, 0.48),
    )
    cuts: tuple = ((((0.48, 0.78), (0.51, 0.68)), 0.085, 0.46),)
    rings: tuple = ()
    bleed: bool = False


def ranges(world_km):
    return dict(
        ranges=[
            dict(
                id="divide",
                points=[(0.19, 0.44), (0.38, 0.34), (0.57, 0.405), (0.76, 0.38)],
                half_width_km=0.094 * world_km,
                peak_m=3500,
                variation=0.46,
            ),
            dict(
                id="spur",
                points=[(0.53, 0.395), (0.65, 0.45), (0.74, 0.58)],
                half_width_km=0.053 * world_km,
                peak_m=1590,
                variation=0.5,
            ),
        ],
        plateaus=[
            dict(center=(0.32, 0.52), radius_km=0.075 * world_km, elevation_m=960)
        ],
    )


def terrain(seed, size, layout=None, spines=None):
    """Build the 6 km parent terrain. Returns height, land mask and structural inputs."""
    if not isinstance(size, int) or not 17 <= size <= 2049:
        raise ValueError("Choose a grid size between 17 and 2049")
    key = int.from_bytes(sha256(seed.encode()).digest()[:8], "little")
    layout = layout or Layout(key)
    cell_km = PARENT_CELL_M / 1000
    config = spines or ranges(cell_km * size)
    f, rng = land_field(layout, size, size)
    land = clean_land(f > 0)
    if not land.any() or land.all():
        raise ValueError("Layout must contain both land and sea")
    ice = np.zeros_like(land)
    elevation = relief(land, rng, size, size)
    params = dict(seed=key, cell_km=cell_km)
    floor = plain_floor(land, **params)
    height, _ = heights_v2(
        elevation,
        land,
        ice,
        land,
        ice,
        ice,
        config,
        **params,
        plain_floor=floor,
        tilt=plain_tilt(land, **params),
        neg_noise_scale=0.35,
        fast=True,
        profile="crest",
    )
    height = mountain_detail(height, land, ice, seed=key)
    # The physical atlas uses half-resolution erosion and preserves the coastal floor.
    h2 = zoom(height, 0.5, order=1)
    l2 = zoom(land.astype(np.float32), 0.5, order=1) > 0.5
    delta = np.maximum(
        erode(h2, l2, np.zeros_like(l2), iters=6, k=0.0105),
        -0.6 * np.maximum(h2 - 5, 0),
    )
    correction = zoom(delta, size / len(h2), order=1)
    height = np.where(land, np.maximum(height + correction, floor), height).astype(
        np.float32
    )
    return height, land, config, key


@dataclass
class World:
    height_m: np.ndarray
    temperature_c: np.ndarray
    precipitation_mm: np.ndarray
    water: np.ndarray
    biome: np.ndarray
    river_order: np.ndarray
    rivers: list
    structure: StructureSpec

    def region(self, west_m, southward_m, width, height, cell_m=12):
        """Refine a registered window without touching the parent data."""
        return sample_window(
            Parent(self.height_m, self.precipitation_mm, self.water),
            self.structure,
            west_m,
            southward_m,
            width,
            height,
            cell_m,
        )

    def drainage(self, west_m, southward_m, width, height):
        """Refine terrain, carve tributaries and derive habitat on an inland 12 m grid."""
        from .drainage import CELL_M, refine, sample_physical

        fields = self.region(west_m, southward_m, width, height, CELL_M)
        x = (west_m + (np.arange(width) + 0.5) * CELL_M) / PARENT_CELL_M - 0.5
        y = (southward_m + (np.arange(height) + 0.5) * CELL_M) / PARENT_CELL_M - 0.5
        return refine(
            fields,
            *(
                sample_physical(getattr(self, name), name, x, y)
                for name in ("precipitation_mm", "temperature_c", "height_m")
            ),
        )

    def save(self, path):
        """Persist the aligned raster products as numeric arrays only."""
        np.savez_compressed(
            path, **{k: v for k, v in vars(self).items() if isinstance(v, np.ndarray)}
        )


def generate(seed="shore", size=257, *, layout=None, spines=None):
    """Build connected terrain, climate, drainage, river, lake and biome layers."""
    if size < 48:
        raise ValueError("Climate needs a grid at least 48 cells across")
    h, land, config, key = terrain(seed, size, layout, spines)
    ice = np.zeros_like(land)
    cell_km = PARENT_CELL_M / 1000
    temp, rain = climate(h, land, ice, seed=key)
    pet = (58.93 * np.clip(temp, 0, 30)).astype(np.float32)
    aridity = (rain / np.maximum(pet, 60.0)).astype(np.float32)
    hydro = hydrology_v2(h, land, ice, rain, pet, aridity, cell_km=cell_km)
    # Thresholds in km³/year scale with basin area for smaller public maps.
    factor = (size / 2048) ** 2
    lake, salt, lines = rivers_and_lakes(
        hydro, h.shape, tuple(v * factor for v in (80.0, 400.0, 2000.0))
    )
    salt = binary_opening(salt, iterations=2)
    water = (~land).astype(np.uint8)
    water[lake & land] = 3
    water[salt & (water == 0)] = 4
    lines = warp_rivers(lines, h.shape, seed=key, amp_px=3.6 * size / 2048)
    mask = Image.new("L", (size, size))
    draw = ImageDraw.Draw(mask)
    for line in lines:
        draw.line(
            [tuple(p) for p in smooth_line(line["points"])],
            fill=line["order"],
            width=1 + (line["order"] > 1),
        )
    order = np.array(mask)
    slope = np.degrees(np.arctan(np.hypot(*np.gradient(h, PARENT_CELL_M)))).astype(
        np.float32
    )
    distance = (distance_transform_edt(land) * cell_km).astype(np.float32)
    wet = binary_dilation(order > 0, iterations=3) | binary_dilation(
        lake | salt, iterations=3
    )
    biome = biomes(
        h, temp, rain, pet, aridity, water, lake | salt, wet, slope, distance
    )
    plateau = config["plateaus"][0]
    extent = size * PARENT_CELL_M
    structure = StructureSpec(
        key,
        tuple(np.array(plateau["center"]) * extent),
        plateau["radius_km"] * 1000,
        tuple(
            (np.array(r["points"]) * extent, r["half_width_km"] * 1000)
            for r in config["ranges"]
        ),
    )
    return World(h, temp, rain, water, biome, order, lines, structure)
