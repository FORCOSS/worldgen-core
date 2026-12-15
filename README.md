# Worldgen Core

Generate an island from a seed, explore its mountain ranges and zoom into a valley. Worldgen Core is a Python library for procedural terrain, climate and drainage. It grew out of a game I’m building.

[Open the atlas ↗](https://forcoss.github.io/worldgen-core/) · [Visit in 3D](https://forcoss.github.io/FORCOSS/) · [Download](https://github.com/FORCOSS/worldgen-core/releases/latest) · [Examples](examples/README.md) · [Roadmap](ROADMAP.md)

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="showcase/atlas.png">
  <img src="showcase/preview.webp" width="800" alt="One island shown as relief, rainfall and biome maps, followed by the Frost and Ember palettes.">
</picture>

[Watch the atlas tour](https://forcoss.github.io/worldgen-core/demo.mp4) · [Atlas screenshot](showcase/atlas.png) · [Rainfall](showcase/rainfall.png)

<details>
<summary>Three palettes for the same terrain</summary>

| Alpine | Ember | Frost |
| --- | --- | --- |
| ![Alpine island](gallery/alpine.png) | ![Autumn island](gallery/ember.png) | ![Snow-covered island](gallery/frost.png) |

</details>

[MIT license](LICENSE) · [How the extraction was checked](examples/README.md#extraction-checks)

## Generate your first island

From a checkout, use a virtual environment with Python 3.11 or newer.

```sh
python -m pip install .
python -m worldgen_core.island --seed FORCOSS --size 193 --out island.png
```

Open `island.png` to see the map. Try a new seed for a different island, or add `--style ember` or `--style frost` to recolor the same terrain.

## Explore the same world

Keep the seed and grid size fixed across exports. These commands use the same layout as [Shoreline](https://forcoss.github.io/FORCOSS/).

```sh
python -m worldgen_core.island --seed FORCOSS --size 193 --out island.obj
python -m worldgen_core.island --seed FORCOSS --size 193 --out layers.npz
```

- **3D terrain.** The OBJ mesh uses physical proportions. Add `--exaggeration 9` for the miniature look of Shoreline or `--lod 2` for a finer mesh.
- **Map layers.** The NPZ contains elevation, temperature, precipitation, water, stream order and biome grids. [See the layer guide](examples/README.md#draw-the-same-island-in-2d-and-3d).
- **Local detail.** Pick an inland window and sample bedrock, soil and habitat. [The regional example](examples/README.md#from-a-continent-to-a-valley) uses a C++17 compiler available as `c++` on macOS or Linux.

## Verification

Run `python -m unittest discover -s tests -v` from the repository root with a C++17 compiler installed.

The 0.3 tests check high noise inputs, protected areas, sediment conservation during slope transport, drainage, physical scale and exact agreement of nested meshes.

## Compatibility

Version 0.3 changes ridge heights, drainage and OBJ proportions. Pin [v0.2.0](https://github.com/FORCOSS/worldgen-core/tree/v0.2.0) to reproduce the first extracted model. Use [v0.1.0](https://github.com/FORCOSS/worldgen-core/tree/v0.1.0) to reproduce the original demonstration. The game retains its own authored maps, geographic constraints, routing boundaries, visual assets and engine integration. Geological time is planned. The current model generates a static world and can simulate seasonal water on it.

For a bug report, include the version, a minimal synthetic example, the expected result and the actual output.
