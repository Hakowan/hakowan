"""Participating-medium grammar model."""

from dataclasses import dataclass

from ....common.color import ColorLike


@dataclass(slots=True)
class Medium:
    """Medium represents a volumetric material inside/outside of a shape.

    Attributes:
        albedo: Single-scattering albedo (default: 0.75).
        scale: Extinction scale multiplier (default: 1.0).
        sigma_t: Optional scalar or RGB extinction coefficient in inverse scene
            units. None leaves Mitsuba's default coefficient (1.0) in place.

    Set ``albedo=0`` with ``sigma_t`` for absorption without scattering.
    """

    albedo: ColorLike = 0.75
    scale: float = 1.0
    sigma_t: float | tuple[float, float, float] | list[float] | None = None
