"""Generate one seeded height field and export styled maps or a terrain mesh."""

import argparse
import struct
import zlib
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates

# Deep sea, shallows, sand, meadow, forest, rock, high rock, snow.
PALETTES = {
    "alpine": "103752 329695 f0cf91 93b968 427d58 45655c 82919a f8f5de",
    "ember": "311e49 685794 ffda9d d8905b c75b37 873c3a 735573 ffe6cc",
    "frost": "153657 47afc1 d0f5f4 88b5cb 618eae 456182 929cc4 f4fbff",
}


def island(seed="shore", size=129):
    """Return a square heightmap. Water lies at zero. The domain spans [-1,1]²."""
    if not 17 <= size <= 2049:
        raise ValueError("Choose a grid size between 17 and 2049")
    rng = np.random.default_rng(
        int.from_bytes(sha256(seed.encode()).digest()[:8], "little")
    )
    y, x = np.mgrid[-1 : 1 : complex(size), -1 : 1 : complex(size)]

    def noise(scale):
        samples = rng.uniform(-1, 1, (scale + 4, scale + 4))
        return map_coordinates(
            samples, [1 + (y + 1) * scale / 2, 1 + (x + 1) * scale / 2], order=3
        )

    broad = noise(5)
    detail = sum(
        noise(k) * a for k, a in [(10, 0.073), (19, 0.034), (38, 0.017), (79, 0.008)]
    )
    coast = 0.25 * (1 - (x / 0.89) ** 2 - ((y + 0.08) / 0.63) ** 2)
    bay = 0.19 * np.exp(-(((y - 0.37) / 0.28) ** 2) - (x / 0.44) ** 2)
    ridge = np.exp(-(((y + 0.25 + 0.08 * np.cos(7 * x)) / 0.26) ** 2) - (x / 0.64) ** 4)
    peaks = ridge * (0.29 + 0.17 * broad + 0.13 * noise(9) + detail)
    h = coast - bay + 0.065 * broad + detail + peaks
    rim = np.maximum(0, (np.maximum(abs(x), abs(y)) - 0.87) * 2)
    return np.maximum(-0.18, h - rim)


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


def write_obj(path, height):
    """Triangulated terrain with Y up, no water plane or textures."""
    rows, cols = height.shape
    with Path(path).open("w", encoding="ascii") as f:
        for j, row in enumerate(height):
            f.writelines(
                f"v {2 * i / (cols - 1) - 1:.6f} {h:.6f} {2 * j / (rows - 1) - 1:.6f}\n"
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
    opt = parser.parse_args()
    terrain = island(opt.seed, opt.size)
    if opt.out.suffix.lower() == ".obj":
        write_obj(opt.out, terrain)
    elif opt.out.suffix.lower() == ".png":
        write_png(opt.out, terrain, opt.style)
    else:
        parser.error("Choose a .png or .obj output file")
