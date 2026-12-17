from .color import generate_color_config
from ...compiler import View
from ...grammar.channel.material import Dielectric

from typing import Any


def generate_medium_config(view: View) -> dict[str, Any]:
    assert view.material_channel is not None
    assert isinstance(view.material_channel, Dielectric)
    assert view.material_channel.medium is not None
    albedo = view.material_channel.medium.albedo
    scale = view.material_channel.medium.scale
    albedo_config: Any
    match albedo:
        case float() | int():
            albedo_config = float(albedo)
        case str() | list() | tuple():
            albedo_config = generate_color_config(albedo)
        case _:
            raise NotImplementedError(f"Unsupported albedo type: {type(albedo)}")

    mi_config: dict[str, Any] = {
        "type": "homogeneous",
        "albedo": albedo_config,
        "scale": float(scale),
    }
    sigma_t = view.material_channel.medium.sigma_t
    if sigma_t is not None:
        if isinstance(sigma_t, (int, float)):
            mi_config["sigma_t"] = float(sigma_t)
        elif isinstance(sigma_t, (tuple, list)):
            values = [float(value) for value in sigma_t]
            max_sigma = max(values, default=0.0)
            if max_sigma > 1.0:
                values = [value / max_sigma for value in values]
                mi_config["scale"] = float(scale * max_sigma)
            mi_config["sigma_t"] = {
                "type": "rgb",
                "value": values,
            }
        else:
            raise NotImplementedError(f"Unsupported sigma_t type: {type(sigma_t)}")
    return mi_config
