# Worldgen Core

Generate an island from a seed, redraw it in three palettes or export the same height field as a 3D mesh. The river toolkit also fits smooth centerlines to a supplied grid route.

| Alpine | Ember | Frost |
| --- | --- | --- |
| ![Alpine island](gallery/alpine.png) | ![Autumn island](gallery/ember.png) | ![Snow-covered island](gallery/frost.png) |

[Roadmap](ROADMAP.md) · [MIT license](LICENSE)

## Try it

Use Python 3.11 or newer. From a checkout, run these commands inside a virtual environment.

```sh
python -m pip install .
python examples/bend.py
python -m unittest discover -s tests -v
```

The example writes `bend.svg` in the current directory. All terrain is synthetic. No external maps, downloads or engine required after installation.

## Draw the same island in 2D and 3D

```sh
python -m worldgen_core.island --seed FORCOSS --size 384 --style alpine --out island.png
python -m worldgen_core.island --seed FORCOSS --size 384 --out island.obj
```

Choose `alpine`, `ember` or `frost` for the PNG. The OBJ is an untextured, Y-up mesh that includes the seafloor. Add a water plane at Y = 0 in your viewer. Use the same seed **and resolution** for matching exports. The seed can be any string.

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

## Scope

Island elevations use normalized coordinates. The river fitter expects metres, with defaults tuned for a 12 m grid. These are independent modules. Automatic drainage, evolving geology and engine integration are outside this release.

For a bug report, include the version, a minimal synthetic example, the expected result and the actual output. Please keep private game assets out of issues.
