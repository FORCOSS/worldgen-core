"""One inland control window on the public island, with a second, finer grid."""

import numpy as np
from worldgen_core.world import generate
from worldgen_core.season import simulate_water


def main():
    world = generate("FORCOSS", 97)
    x = y = 48 * 6000
    fields = world.region(x, y, 192, 192)
    detail = world.region(x + 5, y + 5, 128, 128, cell_m=2)
    np.testing.assert_array_equal(
        fields["height_m"][:22, :22], detail["height_m"][::6, ::6]
    )
    print("Bedrock classes", np.unique(fields["geology"]))
    drainage = world.drainage(x, y, 192, 192)
    print("Channel cells", np.count_nonzero(drainage["channel"]))
    # Seasonal range is an explicit scenario input, in degrees Celsius.
    water = simulate_water(
        world.temperature_c[48, 48:49],
        np.array([24.0]),
        world.precipitation_mm[48, 48:49],
        weather_seed=13,
    )
    print("Second-year runoff in mm", float(water.daily_mm["runoff"][365:].sum()))


if __name__ == "__main__":
    main()
