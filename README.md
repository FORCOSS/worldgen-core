# Worldgen Core

Build a world from a seed, then zoom into an inland region. The same 6 km grid drives the 2D map, the 3D terrain and the regional sampler. Worldgen Core extracts terrain, climate, drainage and ecology algorithms from a game under development. The example uses its own island layout and mountain spines.

[Explore the island in 3D](https://forcoss.github.io/FORCOSS/) · [Download the release](https://github.com/FORCOSS/worldgen-core/releases) · [Roadmap](ROADMAP.md)

| Alpine | Ember | Frost |
| --- | --- | --- |
| ![Alpine island](gallery/alpine.png) | ![Autumn island](gallery/ember.png) | ![Snow-covered island](gallery/frost.png) |

[MIT license](LICENSE) · [How the extraction was checked](#verification)

## Try it

Use Python 3.11 or newer. Regional incision also needs a C++17 compiler available as `c++` on macOS or Linux. From a checkout, run these commands inside a virtual environment.

```sh
python -m pip install .
python examples/bend.py
python examples/region.py
python -m unittest discover -s tests -v
```

The river example writes `bend.svg` in the current directory. All terrain is synthetic. No external maps, downloads or engine required after installation.

## Draw the same island in 2D and 3D

```sh
python -m worldgen_core.island --seed FORCOSS --size 384 --style alpine --out island.png
python -m worldgen_core.island --seed FORCOSS --size 384 --out island.obj
python -m worldgen_core.island --seed FORCOSS --size 384 --out layers.npz
```

Choose `alpine`, `ember` or `frost` for the PNG. The OBJ is an untextured, Y-up mesh that includes the seafloor. Add a water plane at Y = 0 in your viewer. Use the same seed **and resolution** for matching exports. The seed can be any string.

OBJ coordinates use the same scale on all three axes by default. The distance between the first and last column is two scene units, or `(size - 1) × 6000` metres. The PNG palette and the legacy `island()` function still use heights divided by 8500. Pass those normalized heights to `write_obj`. The `World` object stores metres.

For the Shoreline overview, use a display-only vertical exaggeration of 9. Use `--lod` to refine the same map. Changing `--size` creates a different map.

```sh
python -m worldgen_core.island --seed FORCOSS --size 193 --lod 1 --exaggeration 9 --out overview.obj
python -m worldgen_core.island --seed FORCOSS --size 193 --lod 2 --out relief.png
```

[Overview levels](src/worldgen_core/lod.py) 0, 1 and 2 have 6, 3 and 1.5 km vertex spacing. A 193-sample axis becomes 385 and then 769 samples. Intermediate vertices use the regional rock model relative to its interpolated baseline. Shared heights are identical. These are display meshes, separate from the 12 m simulations below. For large worlds request an inclusive parent-index crop such as `overview(world, 2, window=(0, 0, 192, 192))`. The maximum refined side is 2049 vertices. Refined CLI meshes require a parent size of at least 48.

[Relief generation](src/worldgen_core/mountains.py) bounds ridge contributions before cubing, moves material between steep neighbouring cells and cuts valleys along the full-resolution downhill network. The slope threshold describes a six-kilometre average. It should not be used as a local slope limit. The subsequent climate and drainage stages run on the revised DEM.

The NPZ contains six aligned arrays in row-major order. Load it with `numpy.load("layers.npz", allow_pickle=False)`.

| Array | Meaning |
| --- | --- |
| `height_m` | Elevation in metres relative to sea level |
| `temperature_c` | Mean annual temperature in °C |
| `precipitation_mm` | Annual water input in mm |
| `water` | Land 0, ocean 1, lake 3, salt lake 4 |
| `river_order` | Cartographic stream classes 1–3, zero elsewhere |
| `biome` | Climate and terrain classes 1–18, zero for water |

## From a continent to a valley

```python
from worldgen_core.world import generate

world = generate("FORCOSS", 97)
x = y = 48 * 6000
rock = world.region(x, y, 192, 192)
ground = world.drainage(x, y, 192, 192)
print(rock["resistance"].shape, ground["channel"].max())
```

Coordinates start at the northwest outer corner in metres. Columns go east and rows go south. The first two arguments give the upper-left edge of the window. Width and height count samples. Regional cells default to 12 m. An internal halo preserves surface derivatives across overlapping crops.

The parent map combines warped land fields, ridge profiles, tilted plains, stream-power erosion, two wind regimes, runoff accumulation, lake classification and climate-based biomes. [The recipe](src/worldgen_core/world.py) supplies a public layout, height-dependent details and catchment thresholds for a smaller map. Custom ranges use coordinates normalized by map height, with a plateau center and a primary ridge for the bedding direction.

The regional sampler reconstructs the parent surface, adds bedrock, scarps, fractures and weathering, and corrects average heights on a fixed grid. The optional native priority flood then derives potential drainage, incision, deposits, soil and habitat. This example uses open boundaries. It does not impose a main river from the parent map. Choose an inland area with at least half a parent cell of margin. Detailed near-shore routing requires additional boundary conditions.

[Seasonal water](src/worldgen_core/season.py) accepts mean temperature, annual temperature range and precipitation. [Ground cover](src/worldgen_core/cover.py) places rock and low vegetation on a local triangular surface with seasonal wetness. See the [synthetic example](tests/test_cover.py) for the required fields. The 3D viewer uses a separate stylized tree renderer.

## Authored baselines

When [build_relief](src/worldgen_core/authored.py) receives a baseline, water, ice and protected cells retain their source heights. A single cell of untouched terrain surrounds the mask. Over the next twelve parent cells the new elevation blends into the old surface. Free-standing islands generated without a baseline are unchanged by this transition.

## Fit a river

![A gold grid route over a turquoise fitted centerline](bend.svg)

The gold line is the input. The turquoise line is the fit. In [this synthetic example](examples/bend.py), the sharpest heading change measured at 12 m intervals falls from 88.33° to 10.54°. Different terrain and guides will give different results.

```python
import numpy as np
from worldgen_core.rivers import fit

rows, cols = np.indices((140, 320))
height = 500 - 0.1 * cols
rock = np.full(height.shape, 0.3)
route = np.column_stack((np.full(320, 70), np.arange(320)))
result = fit(height, rock, route, cell_m=12.0, bankfull_m3s=3.0)
print(result.curve_xy_m.shape, result.yx.shape)
```

- Supply a finite 2D height grid in metres and a matching resistance field ranging from 0 to 1.
- The guide is an ordered array of unique integer `(row, column)` cells from upstream to downstream. Adjacent steps may be diagonal. Provide at least three points.
- `curve_xy_m` gives dense local `(x, y)` coordinates in metres. The vertical axis follows increasing row indices. `yx` contains the resulting downstream cells. `axis_xy_m` assigns a point on the fitted line to each cell.
- `report` records geometry, terrain adjustments and fit attempts. Invalid inputs raise `ValueError`. A valid guide can still fail the terrain or geometry constraints. Catch `PlanformError` first and inspect its `report` for details.

## Verification

The 0.3 tests check high noise inputs, protected areas, sediment conservation during slope transport, drainage, physical scale and exact agreement of nested meshes.

The original 0.2 extraction was checked against the source generator on identical controls. The 193 × 193 public fixture matched the legacy terrain, temperature, precipitation, flow graph, lake and biome calculations, including 228 river polylines. Three private 27 km regions were replayed against their archived arrays. All 750 compared arrays matched byte for byte across terrain, seasonal water, channel routing and drainage. This is a local reference check. Public CI uses only synthetic and public inputs.

## Compatibility

Version 0.3 changes ridge heights, drainage and OBJ proportions. Pin [v0.2.0](https://github.com/FORCOSS/worldgen-core/tree/v0.2.0) to reproduce the first extracted model. Use [v0.1.0](https://github.com/FORCOSS/worldgen-core/tree/v0.1.0) to reproduce the original demonstration. The game retains its own authored maps, geographic constraints, routing boundaries, visual assets and engine integration. Geological time is planned. The current model generates a static world and can simulate seasonal water on it.

For a bug report, include the version, a minimal synthetic example, the expected result and the actual output.
