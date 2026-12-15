"""Reproduce the static field atlas from the public 193-sample island."""
import json
from pathlib import Path

import numpy as np
from worldgen_core.world import generate

world = generate("FORCOSS", 193)
layers = {
    "height": np.rint(world.height_m).astype(int).tolist(),
    "rain": np.rint(world.precipitation_mm).astype(int).tolist(),
    "biome": world.biome.tolist(),
    "water": world.water.tolist(),
}
Path(__file__).with_name("layers.js").write_text(
    "const atlas = " + json.dumps(layers, separators=(",", ":")) + ";\n"
)
