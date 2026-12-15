# Worldgen Core roadmap

This is a direction for future releases. The first three milestones are available today.

## 0.1 · Terrain and river geometry

- One seeded island height field, three illustrated 2D palettes and an OBJ mesh export.
- A separate fitter for an existing river guide on terrain measured in metres.
- Synthetic fixtures, geometry checks and a worked example.

## 0.2 · Shared physical generation

- Extract land composition, ridge construction, erosion, climate, drainage networks, lakes and biomes.
- Expose regional bedrock, terrain, incision, sediment, habitat and seasonal water kernels.
- Verify the game adapters against archived numeric outputs and use the public island in the profile.

## 0.3 · Relief and display scale

- Constrain ridge uplift, relax steep faces and carve valleys on the original cell grid.
- Preserve physical proportions by default in OBJ and expose explicit vertical exaggeration.
- Generate registered overview meshes and switch them by zoom in Shoreline.

## Next · Connect the layers

- Document grid spacing, units, origin and water level in one portable map format.
- Carry upstream discharge into regional routing across map boundaries. Test flat regions, sinks, confluences and map edges.
- Make the 2D map, 3D terrain and river exports agree in world coordinates. Keep style changes independent of simulation state.
- Add vegetation rules for altitude, slope, soil and available water. Export species and instance transforms separately from engine-specific models.
- Track algorithm versions, deterministic seeds, runtime, memory and output changes for every release.

## Planned · A visual map editor for macOS

Open the app, pick a seed and start shaping an island. Distribute a standalone Mac app and provide an Xcode project that contributors can open and run. The interface should use the same generator as the Python package.

- **Start with a world.** Show an editable example on first launch. Let people enter a seed, roll a new one or lock it while they compare settings.
- **Tune the landscape.** Pair sliders with numeric fields and units for ridge height, erosion strength, rainfall and sea level. Support undo, reset and saving a combination as a preset.
- **See what changed.** Keep the camera fixed while adjusting parameters. Update a quick preview during a drag, then compute the full result on release. Let users compare two versions at the same coordinates.
- **Inspect and export.** Switch between a 2D layer map and a 3D view. Keep display exaggeration separate from physical elevation. Export PNG, OBJ and numeric layers alongside the seed, settings and generator version.

### Open design questions

- How should a Mac app call and distribute the Python core? Compare an embedded runtime with a local worker process.
- Which stages can reuse cached data when one slider moves? A preview should preserve the coastline and landmark positions for a fixed layout. Changing the simulation grid size currently changes the world.
- How should authors edit climate belts and soil rules in the same project? Explore a layer inspector, editable masks and reusable preset files.

## Planned · Realistic high mountains

Keep high mountain ranges possible wherever a world calls for them. A smoothing pass can remove isolated spikes and still flatten a summit that should dominate the skyline.

- Compare the same terrain before and after erosion at physical scale. Track summit elevation, prominence above neighbouring passes, area above elevation bands, slope distribution and valley depth across several seeds and resolutions.
- Include a high-alpine control, a low rolling landscape and a steep lakeshore. Inspect ridge continuity, tributary valleys and transitions into protected terrain in cross-sections and 3D. Check that distant and close views agree on summit positions.
- Use the [0.3.1 public island](https://github.com/FORCOSS/worldgen-core/releases/tag/v0.3.1) as one reference. Its highest sample is 7,133 m on the 193 × 193 grid. Decide which ranges of values to preserve for each landscape. A high summit is optional on other maps.
- Compare against real elevation models sampled at the same spacing. Validate authored worlds separately with their own landmarks and constraints.

## Planned · Custom climates, soils and biomes

Let authors define new environmental types and processes for a world without editing the shared generator. Keep world-specific names, assets and rules in separate presets.

- **Climate belts.** Explore latitude and altitude bands, hand-drawn regions and generated masks. Allow local temperature, rainfall, wind and seasonal patterns, including gradual transitions between zones.
- **Soils and geology.** Define materials by properties such as permeability, water retention, depth and resistance to erosion. Explore how bedrock, slope, sediment and moisture determine where each soil forms.
- **Biomes and vegetation.** Let authors combine climate, soil, water availability and custom environmental fields to determine habitats and plant distribution. Expose which rules selected a type at a given location.
- **Worked example.** Design a fictional rain belt and a porous volcanic soil. Trace how rainfall becomes infiltration, runoff and habitat. Compare with the default world using the same seed.

### Environmental design questions

- How should authors express a preset? Compare editable data files, a visual map editor and code extensions. Decide how to validate units, references and conflicting rules.
- Which inputs are fixed by the author, which are generated, and how should overlapping zones blend? Define how a local exception interacts with a global climate belt.
- How should the simulation handle feedback between soil, runoff, erosion and vegetation? Compare a staged calculation with repeated updates and document how to reproduce a result from a seed and preset version.

## Later · A world through geological time

This is a future research track. The current generator produces a single static landscape.

1. **Moving plates.** Start with seeded lithospheric plates, velocities and crust types. Track boundaries and distinguish convergence, divergence and sliding.
2. **Mountains, volcanoes and islands.** Model uplift, subduction, rifting and hotspots. Accumulate volcanic material over time so that a seamount can grow into an island, erode or subside. Keep the underlying cause inspectable.
3. **Surface evolution.** Alternate tectonic changes with weathering, sediment transport and erosion. Recompute basins, coastlines and river courses as the land changes.
4. **Replay.** Save versioned checkpoints keyed by seed and simulation time. Scrub between eras, compare the same coordinates in 2D and 3D, and branch a run from a saved epoch.
5. **Validate.** Start with small controlled cases such as a divergent ridge, a converging pair, an island arc and an eroding volcanic island. Check mass budgets, numerical stability and reproducible replay before scaling up.

The goal is a plausible, controllable history for generated worlds. Simplified models and their limits should be documented alongside each layer.
