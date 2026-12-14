"""Fit an angular river over a synthetic slope and export an SVG comparison."""

from pathlib import Path

import numpy as np

from worldgen_core.rivers import fit


def main():
    rows, cols = np.indices((160, 360))
    height = 220.0 - 0.15 * cols + 0.0003 * (rows - 80) ** 2
    resistance = np.full(height.shape, 0.3)
    x = np.arange(360)
    y = np.round(np.interp(x, [0, 70, 165, 258, 359], [70, 105, 32, 119, 62])).astype(
        int
    )
    guide = np.column_stack((y, x))
    river = fit(height, resistance, guide, cell_m=12, bankfull_m3s=3.0)
    print("Maximum turn measured at a 12 m interval")
    for key in ("guide", "geometry"):
        degrees = river.report[key]["probe_scales_m"]["12"]["heading_change_deg_max"]
        print(f"{key}: {degrees:.2f}°")

    def path(points):
        return " ".join(f"{x:.2f},{y:.2f}" for x, y in points)

    original = path(guide[:, ::-1] + 0.5)
    fitted = path(river.curve_xy_m / 12)
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="420" viewBox="0 0 360 140">
<rect width="360" height="140" fill="#092427"/>
<g fill="none" stroke-linejoin="round">
<polyline points="{fitted}" stroke="#1b6a78" stroke-width="6"/>
<polyline points="{fitted}" stroke="#8ff5e7" stroke-width="2.3"/>
<polyline points="{original}" stroke="#ffbf64" stroke-width=".7"/>
</g></svg>
"""
    Path("bend.svg").write_text(svg, encoding="utf-8")


if __name__ == "__main__":
    main()
