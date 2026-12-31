"""Uniform OpenEXR environment maps for solid sRGB colors."""

from __future__ import annotations

import hashlib
import os
import struct
import tempfile
from pathlib import Path

import numpy as np
import numpy.typing as npt

from .color import srgb_to_linear


def _attr(name: str, type_name: str, value: bytes) -> bytes:
    return (
        name.encode("ascii")
        + b"\x00"
        + type_name.encode("ascii")
        + b"\x00"
        + struct.pack("<I", len(value))
        + value
    )


def _float_exr_bytes(image: npt.NDArray[np.float32]) -> bytes:
    """Encode a linear RGB image as an uncompressed scanline OpenEXR.

    Radiance RGBE cannot keep a channel below 1/128 of the pixel maximum.
    OpenEXR float is exact and is accepted by the Mitsuba, Blender, and WebGL
    backends. Channels are stored planar in alphabetical order (B, G, R).
    """
    height, width, channels = image.shape
    if channels != 3:
        raise ValueError("Solid environment image must have 3 RGB channels.")
    pixels = np.ascontiguousarray(image, dtype="<f4")
    channel = b""
    for name in (b"B", b"G", b"R"):
        channel += (
            name
            + b"\x00"
            + struct.pack("<i", 2)  # FLOAT
            + b"\x00\x00\x00\x00"  # pLinear + reserved
            + struct.pack("<ii", 1, 1)
        )
    channel += b"\x00"
    box = struct.pack("<iiii", 0, 0, width - 1, height - 1)
    header = b"\x76\x2f\x31\x01" + struct.pack("<I", 2)
    header += _attr("channels", "chlist", channel)
    header += _attr("compression", "compression", b"\x00")
    header += _attr("dataWindow", "box2i", box)
    header += _attr("displayWindow", "box2i", box)
    header += _attr("lineOrder", "lineOrder", b"\x00")
    header += _attr("pixelAspectRatio", "float", struct.pack("<f", 1.0))
    header += _attr("screenWindowCenter", "v2f", struct.pack("<ff", 0.0, 0.0))
    header += _attr("screenWindowWidth", "float", struct.pack("<f", 1.0))
    header += b"\x00"

    plane = width * 4
    payload_size = plane * 3
    data_start = len(header) + height * 8
    offsets = bytearray()
    chunks = bytearray()
    cursor = data_start
    for y in range(height):
        offsets += struct.pack("<Q", cursor)
        row = pixels[y]
        payload = row[:, 2].tobytes() + row[:, 1].tobytes() + row[:, 0].tobytes()
        chunk = struct.pack("<iI", y, payload_size) + payload
        chunks += chunk
        cursor += len(chunk)
    return bytes(header + offsets + chunks)


def _envmap_cache_dir() -> Path:
    """Directory for generated maps that exported scenes keep referencing."""
    configured = os.environ.get("HAKOWAN_CACHE_DIR")
    base = (
        Path(configured).expanduser()
        if configured
        else Path.home() / ".cache" / "hakowan"
    )
    return base / "envmaps"


def _replace_bytes(path: Path, payload: bytes) -> None:
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(fd)
    temporary = Path(name)
    try:
        temporary.write_bytes(payload)
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def solid_envmap_path(rgb: tuple[float, float, float]) -> Path:
    """Return a uniform OpenEXR for ``rgb``, recreating it if the file is gone.

    The path is content-addressed under the hakowan cache, not a random temp
    file, so a later export still names the same location. A missing or
    truncated file is written again on the next resolve.
    """
    linear = np.array([srgb_to_linear(float(c)) for c in rgb], dtype="<f4")
    image = np.empty((2, 4, 3), dtype="<f4")
    image[...] = linear
    payload = _float_exr_bytes(image)
    digest = hashlib.sha256(linear.tobytes()).hexdigest()[:16]
    directory = _envmap_cache_dir()
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"hkw-color-v1-{digest}.exr"
    if path.is_file() and path.stat().st_size == len(payload):
        return path
    _replace_bytes(path, payload)
    return path
