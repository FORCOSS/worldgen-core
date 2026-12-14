"""Bind the deterministic D8 kernel compiled from the current input snapshot."""

import hashlib
import platform
import shutil
import subprocess
import tempfile
from ctypes import CDLL, c_double, c_float, c_int, c_void_p
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np


def _native():
    source = Path(__file__).with_suffix(".cpp").read_bytes()
    compiler = shutil.which("c++")
    if not compiler:
        raise FileNotFoundError("drainage requires a C++17 compiler callable as c++")
    executable = Path(compiler).absolute()
    stat = executable.stat()
    version = subprocess.run([executable, "--version"], check=True, capture_output=True)
    identity = (
        str(executable.resolve()),
        stat.st_dev,
        stat.st_ino,
        stat.st_size,
        stat.st_mtime_ns,
        stat.st_ctime_ns,
        version.stdout,
        version.stderr,
    )
    darwin = platform.system() == "Darwin"
    extension = "dylib" if darwin else "so"
    linkage = "-dynamiclib" if darwin else "-shared"
    flags = ("-std=c++17", "-O3", "-fPIC", linkage)
    return _load_native(source, str(executable), identity, flags, extension)


@lru_cache(maxsize=2)
def _load_native(source, compiler, compiler_identity, flags, extension):
    digest = hashlib.sha256(source).hexdigest()[:16]
    with tempfile.TemporaryDirectory(prefix="worldgen-drainage-") as work:
        source_path = Path(work) / "solver.cpp"
        source_path.write_bytes(source)
        library_path = Path(work) / f"solver-{digest}.{extension}"
        subprocess.run(
            [compiler, *flags, str(source_path), "-o", str(library_path)],
            check=True,
        )
        library = CDLL(str(library_path))
    pointer = c_void_p
    library.drainage_solve.argtypes = [
        pointer,
        c_int,
        c_int,
        pointer,
        c_int,
        pointer,
        pointer,
        pointer,
        pointer,
        pointer,
    ]
    library.drainage_solve.restype = c_int
    library.drainage_profile.argtypes = [
        pointer,
        pointer,
        pointer,
        pointer,
        pointer,
        pointer,
        c_int,
        pointer,
    ]
    library.drainage_profile.restype = None
    library.drainage_sediment.argtypes = [
        pointer,
        pointer,
        pointer,
        pointer,
        pointer,
        pointer,
        pointer,
        c_int,
        c_int,
        pointer,
    ]
    library.drainage_sediment.restype = c_double
    library.drainage_metrics.argtypes = [
        pointer,
        pointer,
        pointer,
        pointer,
        c_int,
        c_int,
        c_float,
        pointer,
        pointer,
    ]
    library.drainage_metrics.restype = None
    library.drainage_ownership.argtypes = [
        pointer,
        pointer,
        pointer,
        pointer,
        c_int,
        c_int,
        c_float,
        pointer,
    ]
    library.drainage_ownership.restype = None
    return library


def _pointer(array):
    return array.ctypes.data


@dataclass
class Grid:
    filled: np.ndarray
    receiver: np.ndarray
    order: np.ndarray
    area: np.ndarray
    outlet: np.ndarray


def _stem(stem, count):
    values = np.asarray(stem)
    if values.ndim != 1 or (
        values.size
        and (values.dtype.kind not in "iu" or values.min() < 0 or values.max() >= count)
    ):
        raise ValueError("stem receiver indices must be valid flat positions")
    return np.ascontiguousarray(values, dtype=np.int32)


def _check(height, grid, channel=None, *layers):
    """Validate NumPy buffers before handing pointers to the native solver."""
    shape = height.shape

    def require(a, dtype, expected):
        if (
            a.shape != expected
            or a.dtype != dtype
            or not a.flags.c_contiguous
            or not a.flags.aligned
        ):
            raise ValueError("Invalid drainage buffer shape, layout or type")

    if len(shape) != 2 or min(shape) < 3 or height.size > np.iinfo(np.int32).max:
        raise ValueError("Invalid drainage dimensions")
    for a in (height, grid.filled, *layers):
        require(a, np.float32, shape)
    if channel is not None:
        require(channel, np.uint8, shape)
    require(grid.order, np.int32, (height.size,))
    require(grid.receiver, np.int32, shape)
    if (
        grid.order.min() < 0
        or grid.order.max() >= height.size
        or grid.receiver.min() < -1
        or grid.receiver.max() >= height.size
    ):
        raise ValueError("Invalid drainage indices")


def solve(height: np.ndarray, stem: np.ndarray) -> Grid:
    shape = height.shape
    if height.dtype != np.float32 or not height.flags.c_contiguous or height.ndim != 2:
        raise ValueError("the DEM must be a contiguous float32 matrix")
    if (
        min(shape) < 3
        or height.size > np.iinfo(np.int32).max
        or not np.isfinite(height).all()
    ):
        raise ValueError("the DEM must have finite elevations and valid dimensions")
    stem = _stem(stem, height.size)
    if stem.ndim != 1 or np.any(stem < 0) or np.any(stem >= height.size):
        raise ValueError("stem receiver indices must be valid flat positions")
    if len(stem):
        y, x = np.unravel_index(stem, shape)
        if len(np.unique(stem)) != len(stem) or np.any(
            np.maximum(np.abs(np.diff(y)), np.abs(np.diff(x))) != 1
        ):
            raise ValueError("stem indices must form a single non-repeating D8 chain")
        if np.any(np.diff(height.ravel()[stem]) > 0.0):
            raise ValueError("the stem must descend to its outlet")
        if y[-1] not in (0, shape[0] - 1) and x[-1] not in (0, shape[1] - 1):
            raise ValueError("the stem must have a boundary outlet")

    filled = np.empty(shape, np.float32)
    receiver = np.empty(shape, np.int32)
    order = np.empty(height.size, np.int32)
    area = np.empty(shape, np.int32)
    outlet = np.empty(shape, np.int32)
    status = _native().drainage_solve(
        _pointer(height),
        *shape,
        _pointer(stem),
        stem.size,
        _pointer(filled),
        _pointer(receiver),
        _pointer(order),
        _pointer(area),
        _pointer(outlet),
    )
    if status:
        raise RuntimeError(f"priority flood failed with status {status}")
    return Grid(filled, receiver, order, area, outlet)


def channel_profile(height, grid, channel, max_cut, cut):
    _check(height, grid, channel, max_cut, cut)
    if not cut.flags.writeable:
        raise ValueError("Cut array must be writable")
    _native().drainage_profile(
        _pointer(height),
        _pointer(grid.filled),
        _pointer(grid.receiver),
        _pointer(grid.order),
        _pointer(channel),
        _pointer(max_cut),
        height.size,
        _pointer(cut),
    )


def sediment(height, grid, channel, cut, capacity):
    _check(height, grid, channel, cut, capacity)
    deposit = np.zeros_like(height)
    exported_depth = _native().drainage_sediment(
        _pointer(height),
        _pointer(grid.filled),
        _pointer(grid.receiver),
        _pointer(grid.order),
        _pointer(channel),
        _pointer(cut),
        _pointer(capacity),
        *height.shape,
        _pointer(deposit),
    )
    if exported_depth < 0:
        raise RuntimeError("native sediment transport failed")
    return deposit, exported_depth


def channel_distance(height, grid, channel, spacing):
    _check(height, grid, channel)
    distance = np.empty_like(height)
    hand = np.empty_like(height)
    _native().drainage_metrics(
        _pointer(height),
        _pointer(grid.receiver),
        _pointer(grid.order),
        _pointer(channel),
        height.size,
        height.shape[1],
        spacing,
        _pointer(distance),
        _pointer(hand),
    )
    return distance, hand


def ownership(fill, grid, stem, maximum_fill):
    _check(fill, grid)
    stem = _stem(stem, fill.size)
    if len(stem) > fill.size:
        raise ValueError("Stem too long")
    owner = np.empty(fill.shape, np.int32)
    _native().drainage_ownership(
        _pointer(fill),
        _pointer(grid.receiver),
        _pointer(grid.order),
        _pointer(stem),
        stem.size,
        fill.size,
        maximum_fill,
        _pointer(owner),
    )
    return owner
