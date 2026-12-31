"""Procedural studio environment-map generation."""

from __future__ import annotations

import math
import os
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Sequence

import numpy as np
import numpy.typing as npt

from ..common.color import ColorLike, srgb_to_linear, srgb_to_linear_array
from ..common.to_color import to_color
from .emitter import Envmap


def _linear_color(value: ColorLike, name: str) -> npt.NDArray[np.float32]:
    """Convert a user-facing sRGB color to a validated linear RGB triplet."""
    color = np.asarray(to_color(value).data, dtype=np.float64)
    if color.shape != (3,) or not np.all(np.isfinite(color)):
        raise ValueError(f"{name} must be a finite RGB color.")
    if np.any((color < 0.0) | (color > 1.0)):
        raise ValueError(f"{name} channels must be in [0, 1].")
    return srgb_to_linear_array(color).astype(np.float32)


def _softbox_channel(values: npt.NDArray[np.uint8]) -> bytes:
    """Encode one Radiance HDR RLE channel."""
    result = bytearray()
    width = len(values)
    index = 0

    def run_length(start: int) -> int:
        end = start + 1
        while end < width and values[end] == values[start] and end - start < 127:
            end += 1
        return end - start

    while index < width:
        run = run_length(index)
        if run >= 4:
            result.extend((128 + run, int(values[index])))
            index += run
            continue

        literal_start = index
        index += run
        while index < width and index - literal_start < 128:
            run = run_length(index)
            if run >= 4:
                break
            count = min(run, 128 - (index - literal_start))
            index += count
        literal_count = index - literal_start
        result.append(literal_count)
        result.extend(values[literal_start:index].tobytes())

    return bytes(result)


def _write_radiance_hdr(
    filename: Path, image: npt.NDArray[np.float32], *, overwrite: bool
) -> None:
    """Write a linear RGB image as a Radiance RGBE HDR file."""
    height, width, channels = image.shape
    if channels != 3:
        raise ValueError("Studio environment image must have 3 RGB channels.")

    maximum = np.max(image, axis=2)
    nonzero = maximum > 1e-32
    mantissa, exponent = np.frexp(maximum)
    factor = np.zeros_like(maximum)
    factor[nonzero] = mantissa[nonzero] * 256.0 / maximum[nonzero]

    rgbe = np.zeros((height, width, 4), dtype=np.uint8)
    rgbe[:, :, :3] = np.clip(image * factor[:, :, None], 0.0, 255.0).astype(np.uint8)
    rgbe[:, :, 3] = np.where(nonzero, exponent + 128, 0).astype(np.uint8)

    created = False
    try:
        with filename.open("wb" if overwrite else "xb") as stream:
            # Only a file this call created may be removed; a failed exclusive
            # open means another writer owns the path.
            created = not overwrite
            stream.write(b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n")
            stream.write(f"-Y {height} +X {width}\n".encode("ascii"))
            for row in rgbe:
                stream.write(bytes((2, 2, width >> 8, width & 0xFF)))
                for channel in range(4):
                    stream.write(_softbox_channel(row[:, channel]))
    except BaseException:
        if created:
            filename.unlink(missing_ok=True)
        raise


@lru_cache
def _solid_envmap_path(rgb: tuple[float, float, float]) -> Path:
    """Create a uniform HDR asset usable by all rendering backends."""
    linear = np.array([srgb_to_linear(c) for c in rgb], dtype=np.float32)
    image = np.broadcast_to(linear, (32, 64, 3))
    # Keep the file available after rendering, as exported scenes can refer to it.
    fd, name = tempfile.mkstemp(prefix="hkw-color-", suffix=".hdr")
    os.close(fd)
    path = Path(name)
    try:
        _write_radiance_hdr(path, image, overwrite=True)
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    return path


def studio_envmap(
    filename: str | Path,
    *,
    background_color: ColorLike = "#b8d7ef",
    horizon_color: ColorLike = "#edf6ff",
    softbox_color: ColorLike = "white",
    softbox_intensity: float = 8.0,
    softbox_positions: Sequence[tuple[float, float]] = (
        (0.18, 0.40),
        (0.78, 0.56),
        (0.50, 0.20),
    ),
    softbox_size: tuple[float, float] = (0.14, 0.30),
    resolution: tuple[int, int] = (512, 256),
    scale: float = 1.0,
    up: Sequence[float] = (0.0, 1.0, 0.0),
    rotation: float = 180.0,
    overwrite: bool = False,
) -> Envmap:
    """Generate a configurable equirectangular studio HDR map and return an Envmap.

    Colors are sRGB inputs converted to linear radiance. Background colors form
    a smooth zenith-to-horizon gradient; rectangular softboxes add HDR radiance
    at normalized equirectangular ``(u, v)`` positions. The generated Radiance
    ``.hdr`` file is usable by Mitsuba and Blender.

    Args:
        filename: Destination path. Must have a ``.hdr`` suffix.
        background_color: Zenith/background color in sRGB.
        horizon_color: Horizon color in sRGB.
        softbox_color: Softbox color in sRGB.
        softbox_intensity: Linear radiance added inside each softbox.
        softbox_positions: Sequence of normalized ``(u, v)`` softbox centers.
            ``u`` wraps horizontally; ``v`` ranges from the top to bottom pole.
        softbox_size: Softbox ``(width, height)`` as fractions of the map size.
        resolution: Equirectangular ``(width, height)`` in pixels.
        scale: Environment emitter intensity multiplier.
        up: Environment up vector, passed to :class:`Envmap`.
        rotation: Environment rotation in degrees, passed to :class:`Envmap`.
        overwrite: Replace an existing destination when true.

    Returns:
        An :class:`Envmap` configured to use the generated HDR file.
    """
    path = Path(filename).expanduser()
    if path.suffix.lower() != ".hdr":
        raise ValueError("Studio environment filename must use the .hdr suffix.")
    if os.path.lexists(path) and not overwrite:
        raise FileExistsError(path)

    width, height = resolution
    if (
        isinstance(width, bool)
        or isinstance(height, bool)
        or width < 8
        or width > 32767
        or height < 3
        or height > 8192
        or width * height > 16_777_216
    ):
        raise ValueError(
            "Studio environment resolution must be within 8..32767 by 3..8192 and 16M pixels."
        )

    intensity = float(softbox_intensity)
    if not math.isfinite(intensity) or intensity < 0.0 or intensity > 1_000_000.0:
        raise ValueError("softbox_intensity must be finite and in [0, 1e6].")
    sx, sy = (float(softbox_size[0]), float(softbox_size[1]))
    if not (
        math.isfinite(sx) and math.isfinite(sy) and 0.0 < sx <= 1.0 and 0.0 < sy <= 1.0
    ):
        raise ValueError("softbox_size values must be finite fractions in (0, 1].")

    background = _linear_color(background_color, "background_color")
    horizon = _linear_color(horizon_color, "horizon_color")
    softbox = _linear_color(softbox_color, "softbox_color")
    positions = np.asarray(tuple(softbox_positions), dtype=np.float64)
    if positions.size == 0:
        positions = positions.reshape((0, 2))
    if (
        positions.ndim != 2
        or positions.shape[1] != 2
        or not np.all(np.isfinite(positions))
        or np.any((positions[:, 0] < 0.0) | (positions[:, 0] >= 1.0))
        or np.any((positions[:, 1] < 0.0) | (positions[:, 1] > 1.0))
    ):
        raise ValueError("softbox_positions must contain normalized (u, v) pairs.")

    envmap = Envmap(filename=path.resolve(), scale=scale, up=up, rotation=rotation)

    u = (np.arange(width, dtype=np.float32) + 0.5) / width
    v = (np.arange(height, dtype=np.float32) + 0.5) / height
    horizon_weight = np.exp(-0.5 * ((v - 0.5) / 0.24) ** 2).astype(np.float32)
    image = (
        background[None, None, :] * (1.0 - horizon_weight[:, None, None])
        + horizon[None, None, :] * horizon_weight[:, None, None]
    )
    image = np.repeat(image, width, axis=1)

    feather_u = max(sx * 0.08, 1.0 / width)
    feather_v = max(sy * 0.08, 1.0 / height)
    for center_u, center_v in positions:
        delta_u = np.abs(u - center_u)
        delta_u = np.minimum(delta_u, 1.0 - delta_u)
        delta_v = np.abs(v - center_v)

        x = np.clip((sx * 0.5 + feather_u - delta_u) / (2.0 * feather_u), 0.0, 1.0)
        y = np.clip((sy * 0.5 + feather_v - delta_v) / (2.0 * feather_v), 0.0, 1.0)
        x = x * x * (3.0 - 2.0 * x)
        y = y * y * (3.0 - 2.0 * y)
        image += (
            (y[:, None] * x[None, :])[:, :, None] * softbox[None, None, :] * intensity
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    _write_radiance_hdr(path, image, overwrite=overwrite)
    return envmap
