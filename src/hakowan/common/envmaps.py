from pathlib import Path

from .color import ColorLike
from .solid_envmap import solid_envmap_path
from .to_color import to_color

envmaps_dir = Path(__file__).parents[1] / "envmaps"

envmaps = {
    "museum": envmaps_dir / "museum.exr",
    "studio": envmaps_dir / "studio.hdr",
}
DEFAULT_ENVMAP = envmaps["museum"]


def _classify_envmap(
    path: str | Path | None, preset: ColorLike | None
) -> Path | tuple[float, float, float]:
    """Return a bundled or user path, or the sRGB triplet of a solid color."""
    if preset is None:
        return Path(path) if path is not None else DEFAULT_ENVMAP
    if path is not None:
        raise ValueError("Environment path and preset are mutually exclusive.")
    if isinstance(preset, str) and preset in envmaps:
        return envmaps[preset]

    try:
        r, g, b = to_color(preset).data
        alpha = preset[3:] if isinstance(preset, (list, tuple)) else ()
        if all(0.0 <= channel <= 1.0 for channel in (r, g, b, *alpha)):
            return float(r), float(g), float(b)
    except (AssertionError, OverflowError, TypeError, ValueError) as exc:
        raise ValueError(
            f"Invalid environment preset {preset!r}: expected museum, studio, "
            "or a valid sRGB color."
        ) from exc
    raise ValueError("Environment color channels must be in [0, 1].")


def validate_envmap_source(path: str | Path | None, preset: ColorLike | None) -> None:
    """Reject ambiguous sources and invalid solid-color presets."""
    _classify_envmap(path, preset)


def resolve_envmap_path(path: str | Path | None, preset: ColorLike | None) -> Path:
    """Return the file backends should load, creating a solid map if needed."""
    source = _classify_envmap(path, preset)
    if isinstance(source, tuple):
        return solid_envmap_path(source)
    return source
