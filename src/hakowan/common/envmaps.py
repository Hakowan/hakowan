from pathlib import Path

from .color import ColorLike
from .to_color import to_color

envmaps_dir = Path(__file__).parents[1] / "envmaps"

envmaps = {
    "museum": envmaps_dir / "museum.exr",
    "studio": envmaps_dir / "studio.hdr",
}
DEFAULT_ENVMAP = envmaps["museum"]


def validate_envmap_source(
    path: str | Path | None, preset: ColorLike | None
) -> tuple[float, float, float] | None:
    """Validate the source and return the sRGB triplet for a solid environment."""
    if preset is None:
        return None
    if path is not None:
        raise ValueError("Environment path and preset are mutually exclusive.")
    if isinstance(preset, str) and preset in envmaps:
        return None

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
