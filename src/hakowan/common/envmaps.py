from pathlib import Path

envmaps_dir = Path(__file__).parents[1] / "envmaps"

envmaps = {
    "museum": envmaps_dir / "museum.exr",
    "studio": envmaps_dir / "studio.hdr",
}
DEFAULT_ENVMAP = envmaps["museum"]


def validate_envmap_source(path: str | Path | None, preset: str | None) -> None:
    """Reject ambiguous sources and unknown built-in environment names."""
    if preset is None:
        return
    if path is not None:
        raise ValueError("Environment path and preset are mutually exclusive.")
    if preset not in envmaps:
        raise ValueError(
            f"Unknown environment preset {preset!r}. Choose from: {', '.join(envmaps)}."
        )
