"""Generate one seeded height field and export styled maps or a terrain mesh."""

import argparse
import struct
import zlib
from pathlib import Path

import numpy as np

from .lod import height_scale, overview
from .world import generate
from .world import terrain as build_terrain

# Deep sea, shallows, sand, meadow, forest, rock, high rock, snow.
PALETTES = {
    "alpine": "103752 329695 f0cf91 93b968 427d58 45655c 82919a f8f5de",
    "ember": "311e49 685794 ffda9d d8905b c75b37 873c3a 735573 ffe6cc",
    "frost": "153657 47afc1 d0f5f4 88b5cb 618eae 456182 929cc4 f4fbff",
}


def island(seed="shore", size=129):
    """Return a square heightmap. Water lies at zero. The domain spans [-1,1]²."""
    height, _, _, _ = build_terrain(seed, size)
    return height / 8500.0


def colors(height, style="alpine"):
    """Hypsometric tints with hillshade from the north-west."""
    palette = np.array([list(bytes.fromhex(c)) for c in PALETTES[style].split()])
    tint = palette[np.digitize(height, [-0.065, 0, 0.026, 0.13, 0.24, 0.34, 0.47])]
    dy, dx = np.gradient(height, 2 / (len(height) - 1))
    shade = np.clip((dx + dy) * 0.20, -0.35, 0.24)
    return np.clip(tint * (1 + shade[:, :, None]), 0, 255).astype(np.uint8)


def write_png(path, height, style="alpine"):
    rgb = colors(height, style)

    def chunk(key, data):
        return (
            struct.pack(">I", len(data))
            + key
            + data
            + struct.pack(">I", zlib.crc32(key + data))
        )

    header = struct.pack(">IIBBBBB", *rgb.shape[1::-1], 8, 2, 0, 0, 0)
    scanlines = b"".join(b"\0" + row.tobytes() for row in rgb)
    Path(path).write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(scanlines))
        + chunk(b"IEND", b"")
    )


def write_obj(path, height, *, exaggeration=1.0, cell_m=6000):
    """Triangulated terrain with Y up, no water plane or textures."""
    rows, cols = height.shape
    scale = height_scale(cols, 2, exaggeration, cell_m)
    elevation = height.astype(float) * 8500 * scale
    with Path(path).open("w", encoding="ascii") as f:
        for j, row in enumerate(elevation):
            f.writelines(
                f"v {2 * i / (cols - 1) - 1:.6f} {h:.6f} {(2 * j - (rows - 1)) / (cols - 1):.6f}\n"
                for i, h in enumerate(row)
            )
        for j in range(rows - 1):
            for i in range(cols - 1):
                a = j * cols + i + 1
                f.write(
                    f"f {a} {a + cols} {a + 1}\nf {a + 1} {a + cols} {a + cols + 1}\n"
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", default="shore")
    parser.add_argument("--size", type=int, default=129)
    parser.add_argument("--style", choices=PALETTES, default="alpine")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--exaggeration",
        type=float,
        default=1.0,
        help="OBJ vertical exaggeration, 1 for physical scale",
    )
    parser.add_argument(
        "--lod",
        type=int,
        choices=(0, 1, 2),
        default=0,
        help="Nested geometry for OBJ or PNG",
    )
    opt = parser.parse_args()
    if opt.exaggeration != 1 and opt.out.suffix.lower() != ".obj":
        parser.error("--exaggeration applies only to OBJ")
    if opt.out.suffix.lower() == ".npz":
        if opt.lod:
            parser.error("NPZ stores the simulation grid; use OBJ or PNG for --lod")
        generate(opt.seed, opt.size).save(opt.out)
        raise SystemExit(0)
    terrain = (
        overview(generate(opt.seed, opt.size), opt.lod) / 8500
        if opt.lod
        else island(opt.seed, opt.size)
    )
    if opt.out.suffix.lower() == ".obj":
        write_obj(
            opt.out, terrain, exaggeration=opt.exaggeration, cell_m=6000 / 2**opt.lod
        )
    elif opt.out.suffix.lower() == ".png":
        write_png(opt.out, terrain, opt.style)
    else:
        parser.error("Choose a .png, .npz or .obj output file")
