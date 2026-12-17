"""Invocation-time camera, lighting, output, sampling, and integration settings."""

from .config import Config
from .studio import studio_envmap
from .render_pass import (
    RenderPass,
    ALBEDO,
    DEPTH,
    NORMAL,
    FACET_ID,
    RENDER_PASSES,
    get_render_pass,
    aov_path,
)

from . import emitter
from . import film
from . import integrator
from . import sampler
from . import sensor
from . import render_pass

__all__ = [
    "Config",
    "studio_envmap",
    "RenderPass",
    "ALBEDO",
    "DEPTH",
    "NORMAL",
    "FACET_ID",
    "RENDER_PASSES",
    "get_render_pass",
    "aov_path",
    "emitter",
    "film",
    "integrator",
    "sampler",
    "sensor",
    "render_pass",
]
