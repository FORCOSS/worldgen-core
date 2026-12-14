"""Deterministic pre-fluvial terrain and bedrock data for a 27 km survey."""

import numpy as np
from scipy.ndimage import maximum_filter

from .grid import PARENT_CELL_M, Parent, interpolate
from .structure import Structure, StructureSpec, bedrock, transition

CELL_M = 12
CELL_COUNT = 2250

CORRECTION_CELL_M = 60
STRIP_ROWS = 128
ROCK_TYPES = {
    0: "protected terrain",
    1: "quartz sandstone caprock",
    2: "siltstone",
    3: "carbonate bench rock",
    4: "metasedimentary rock",
    5: "weathered bedrock",
    6: "angular scree and talus",
    7: "colluvium",
}
FIELD_UNITS = {
    "height_m": "m above ordinary sea level",
    "parent_m": "m above ordinary sea level",
    "residual_m": "m relative to interpolated parent",
    "resistance": "fraction",
    "permeability": "fraction",
    "bedding_m": "m relative to bottom of local 154 m bed package",
    "incision_m": "m of structural ravine relief before weathering and correction",
    "regolith_m": "m",
    "fracture": "fraction",
    "weathering": "fraction",
    "scarp": "fraction",
    "talus": "fraction",
    "rock": "surface material ID",
    "geology": "bedrock ID",
}


def _centre_axis(edge_m, length, cell_m, halo=0):
    # Use integer millimetres and convert once. Shared coordinates stay exact
    # across different crop origins and at the 0.4 m active-cell spacing.
    origin_mm = round(edge_m * 1000)
    cell_mm = round(cell_m * 1000)
    if cell_mm < 1:
        raise ValueError("cell spacing must be at least one millimetre")
    return (2 * origin_mm + (2 * np.arange(-halo, length + halo) + 1) * cell_mm) / 2000


def _detail_means(parent, context, x, y):
    """Integrate structure on a fixed world grid, independently of target LOD."""
    ix = max(0, int(x[0] // PARENT_CELL_M) - 3)
    iy = max(0, int(y[0] // PARENT_CELL_M) - 3)
    width = min(parent.shape[1], int(x[-1] // PARENT_CELL_M) + 4) - ix
    height = min(parent.shape[0], int(y[-1] // PARENT_CELL_M) + 4) - iy
    ratio = PARENT_CELL_M // CORRECTION_CELL_M
    grid_x = _centre_axis(ix * PARENT_CELL_M, width * ratio, CORRECTION_CELL_M)
    correction = np.empty((height, width), dtype=np.float64)
    for row in range(height):
        grid_y = _centre_axis((iy + row) * PARENT_CELL_M, ratio, CORRECTION_CELL_M)
        relief = bedrock(parent, context, grid_x, grid_y, materials=False)
        accumulator = relief.reshape(ratio, width, ratio).sum(axis=2, dtype=np.float64)
        correction[row] = accumulator.sum(axis=0, dtype=np.float64) / (ratio * ratio)
    return correction, (ix, iy)


def _material_cover(fields, cell_m, search_cells):
    height = fields["height_m"]
    north, east = np.gradient(height, cell_m)
    slope = np.hypot(north, east)
    scarp = transition(slope, 0.38, 0.98) * (0.53 + 0.47 * fields["resistance"])
    hood = 2 * search_cells + 1
    nearby_wall = maximum_filter(scarp, size=hood, mode="nearest")
    upper_relief = maximum_filter(height, size=hood, mode="nearest") - height
    apron = transition(upper_relief, 3.5, 23)
    talus = (
        nearby_wall
        * apron
        * transition(slope, 0.11, 0.29)
        * (1 - transition(slope, 0.49, 0.81))
    )
    regolith = (
        (0.09 + 2.4 * fields["weathering"] ** 2) * (1 - 0.96 * scarp)
        + 2.5 * talus
        + 0.4 * transition(fields["incision_m"], 14, 42)
    )
    rock = fields["geology"].copy()
    rock[(regolith > 0.58) & (scarp < 0.43)] = 5
    rock[(regolith > 1.22) & (slope < 0.23)] = 7
    rock[talus > 0.35] = 6
    rock[fields["land"] == 0] = 0
    return dict(
        rock=rock,
        scarp=scarp * fields["land"],
        talus=talus * fields["land"],
        regolith_m=regolith * fields["land"],
    )


def sample_window(
    parent: Parent,
    spec: StructureSpec,
    west_m: float,
    southward_m: float,
    width: int,
    height: int,
    cell_m: float = CELL_M,
) -> dict:
    """Sample any half-open window whose origin is the northwest outer corner.

    Width and height count cell centres. Y/southward increases with row. The
    small internal halo is for surface derivatives and colluvium provenance.
    """
    if width < 1 or height < 1 or cell_m <= 0:
        raise ValueError("positive raster dimensions and spacing are required")

    search_cells = max(1, round(96 / cell_m))
    halo = search_cells + 2
    x = _centre_axis(west_m, width, cell_m, halo)
    y = _centre_axis(southward_m, height, cell_m, halo)
    parent.validate(x[halo:-halo], y[halo:-halo])
    # Only the halo may touch the raster limit. Clamping keeps
    # edge estimates defined without inventing samples outside the atlas.
    x = np.clip(x, 0, parent.shape[1] * PARENT_CELL_M - 0.001)
    y = np.clip(y, 0, parent.shape[0] * PARENT_CELL_M - 0.001)
    context = Structure(parent, x, y, spec)
    correction, origin = _detail_means(parent, context, x, y)
    fields = {}
    for row in range(0, len(y), STRIP_ROWS):
        limit = min(row + STRIP_ROWS, len(y))
        yp = y[row:limit]
        layers = bedrock(parent, context, x, yp)
        reference = interpolate(parent.height, x, yp, conservative=True)
        baseline = layers["parent_m"]
        balancing = interpolate(correction, x, yp, origin=origin, conservative=True)
        delta = (reference - baseline - balancing) * layers["land"] + layers.pop(
            "relief_m"
        )
        layers["height_m"] = baseline + delta
        layers["residual_m"] = layers["height_m"] - baseline
        for name, layer in layers.items():
            if name not in fields:
                dtype = np.uint8 if name == "geology" else np.float32
                fields[name] = np.empty((len(y), len(x)), dtype=dtype)
            fields[name][row:limit] = layer

    fields.update(_material_cover(fields, cell_m, search_cells))
    return {name: fields[name][halo:-halo, halo:-halo].copy() for name in FIELD_UNITS}
