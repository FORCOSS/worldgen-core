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

## Later · A world through geological time

This is a future research track. The current generator produces a single static landscape.

1. **Moving plates.** Start with seeded lithospheric plates, velocities and crust types. Track boundaries and distinguish convergence, divergence and sliding.
2. **Mountains, volcanoes and islands.** Model uplift, subduction, rifting and hotspots. Accumulate volcanic material over time so that a seamount can grow into an island, erode or subside. Keep the underlying cause inspectable.
3. **Surface evolution.** Alternate tectonic changes with weathering, sediment transport and erosion. Recompute basins, coastlines and river courses as the land changes.
4. **Replay.** Save versioned checkpoints keyed by seed and simulation time. Scrub between eras, compare the same coordinates in 2D and 3D, and branch a run from a saved epoch.
5. **Validate.** Start with small controlled cases such as a divergent ridge, a converging pair, an island arc and an eroding volcanic island. Check mass budgets, numerical stability and reproducible replay before scaling up.

The goal is a plausible, controllable history for generated worlds. Simplified models and their limits should be documented alongside each layer.
