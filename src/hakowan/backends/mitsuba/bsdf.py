from .texture import generate_texture_config
from .color import generate_color_config

from ...compiler import View
from ...grammar.channel.material import (
    Conductor,
    Dielectric,
    Diffuse,
    Hair,
    Material,
    Plastic,
    Principled,
    RoughConductor,
    RoughDielectric,
    RoughPlastic,
    ThinDielectric,
    ThinPrincipled,
)
from ...grammar.channel import BumpMap, NormalMap
from ...grammar.texture import Texture
from ...common import logger
from ...common.color import ColorLike

from typing import Any
import lagrange


def generate_float_color_texture_config(
    mesh: lagrange.SurfaceMesh,
    tex: ColorLike | Texture,
    is_color: bool = False,
    is_primitive: bool = False,
) -> dict | float:
    match tex:
        case float() | int():
            return float(tex)
        case str() | list() | tuple():
            assert is_color
            return generate_color_config(tex)
        case Texture():
            return generate_texture_config(mesh, tex, is_color, is_primitive)
        case _:
            raise NotImplementedError(f"Unsupported type: {type(tex)}")


def generate_diffuse_bsdf_config(
    mesh: lagrange.SurfaceMesh, mat: Diffuse, is_primitive
) -> dict[str, Any]:
    reflectance = generate_float_color_texture_config(
        mesh, mat.reflectance, True, is_primitive
    )
    mi_config: dict[str, Any]
    if is_primitive and isinstance(reflectance, dict) and "colors" in reflectance:
        mi_config = {
            f"bsdf_{i:06}": {
                "type": "diffuse",
                "reflectance": generate_color_config(color),
            }
            for i, color in enumerate(reflectance["colors"])
        }
    else:
        mi_config = {"type": "diffuse", "reflectance": reflectance}
    return mi_config


def generate_conductor_bsdf_config(
    mesh: lagrange.SurfaceMesh, mat: Conductor
) -> dict[str, Any]:
    mi_config = {
        "type": "conductor",
        "material": mat.material,
    }
    return mi_config


def generate_rough_conductor_bsdf_config(
    mesh: lagrange.SurfaceMesh, mat: RoughConductor
) -> dict[str, Any]:
    mi_config: dict[str, Any] = {
        "type": "roughconductor",
        "material": mat.material,
        "distribution": mat.distribution,
        "alpha": generate_float_color_texture_config(mesh, mat.alpha),
    }
    return mi_config


def generate_plastic_bsdf_config(
    mesh: lagrange.SurfaceMesh, mat: Plastic
) -> dict[str, Any]:
    mi_config: dict[str, Any] = {
        "type": "plastic",
        "diffuse_reflectance": generate_float_color_texture_config(
            mesh, mat.diffuse_reflectance, True
        ),
        "specular_reflectance": generate_float_color_texture_config(
            mesh, mat.specular_reflectance
        ),
    }
    return mi_config


def generate_rough_plastic_bsdf_config(
    mesh: lagrange.SurfaceMesh, mat: RoughPlastic
) -> dict[str, Any]:
    mi_config: dict[str, Any] = {
        "type": "roughplastic",
        "diffuse_reflectance": generate_float_color_texture_config(
            mesh, mat.diffuse_reflectance, True
        ),
        "specular_reflectance": generate_float_color_texture_config(
            mesh, mat.specular_reflectance
        ),
        "distribution": mat.distribution,
        "alpha": mat.alpha,
    }
    return mi_config


def generate_principled_bsdf_config(
    mesh: lagrange.SurfaceMesh, mat: Principled, is_primitive: bool, thin: bool = False
) -> dict[str, Any]:
    # Extract color, roughness, metallic
    colors = generate_float_color_texture_config(mesh, mat.color, True, is_primitive)
    roughness = generate_float_color_texture_config(
        mesh, mat.roughness, False, is_primitive
    )
    metallic = generate_float_color_texture_config(
        mesh, mat.metallic, False, is_primitive
    )

    n: int | None = None

    # Check size and generate getters
    if isinstance(colors, dict) and "colors" in colors:
        n = len(colors["colors"])

        def get_color(i):
            return generate_color_config(colors["colors"][i])
    else:

        def get_color(i):
            return colors

    if isinstance(roughness, dict) and "values" in roughness:
        if n is None:
            n = len(roughness["values"])
        else:
            assert n == len(roughness["values"])

        def get_roughness(i):
            return roughness["values"][i]
    else:

        def get_roughness(i):
            return roughness

    if isinstance(metallic, dict) and "values" in metallic:
        if n is None:
            n = len(metallic["values"])
        else:
            assert n == len(metallic["values"])

        def get_metallic(i):
            return metallic["values"][i]
    else:

        def get_metallic(i):
            return metallic

    mat_name = "principled" if not thin else "principledthin"
    base_config: dict[str, Any] = {
        "anisotropic": mat.anisotropic,
        "spec_trans": mat.spec_trans,
        "eta": mat.eta,
        "spec_tint": mat.spec_tint,
        "sheen": mat.sheen,
        "sheen_tint": mat.sheen_tint,
        "flatness": generate_color_config(mat.flatness),
    }
    if thin:
        assert isinstance(mat, ThinPrincipled)
        base_config["diff_trans"] = mat.diff_trans
    if n is None:
        mi_config: dict[str, Any] = {
            "type": mat_name,
            "base_color": generate_float_color_texture_config(mesh, mat.color, True),
            "roughness": generate_float_color_texture_config(mesh, mat.roughness),
            "metallic": generate_float_color_texture_config(mesh, mat.metallic),
        } | base_config
    else:
        mi_config = {
            f"bsdf_{i:06}": {
                "type": mat_name,
                "base_color": get_color(i),
                "roughness": get_roughness(i),
                "metallic": get_metallic(i),
            }
            | base_config
            for i in range(n)
        }
    return mi_config


def generate_dielectric_bsdf_config(
    mesh: lagrange.SurfaceMesh, mat: Dielectric
) -> dict[str, Any]:
    return {
        "type": "dielectric",
        "int_ior": mat.int_ior,
        "ext_ior": mat.ext_ior,
        "specular_reflectance": mat.specular_reflectance,
        "specular_transmittance": _generate_transmittance_config(
            mat.color, mat.specular_transmittance
        ),
    }


def _generate_transmittance_config(
    color: ColorLike, strength: float
) -> float | dict[str, Any]:
    transmittance = generate_color_config(color)
    if transmittance["value"] == [1.0, 1.0, 1.0]:
        return strength
    scaled = [channel * strength for channel in transmittance["value"]]
    if any(channel < 0.0 or channel > 1.0 for channel in scaled):
        # The rgb shorthand loads a bounded reflectance texture. An explicit
        # sRGB spectrum can retain these already-linear transmission values.
        return {"type": "srgb", "color": scaled, "unbounded": True}
    transmittance["value"] = scaled
    return transmittance


def generate_thin_dielectric_bsdf_config(
    mesh: lagrange.SurfaceMesh, mat: ThinDielectric
) -> dict[str, Any]:
    transmittance = _generate_transmittance_config(
        mat.color, mat.specular_transmittance
    )
    return {
        "type": "thindielectric",
        "int_ior": mat.int_ior,
        "ext_ior": mat.ext_ior,
        "specular_reflectance": mat.specular_reflectance,
        "specular_transmittance": transmittance,
    }


def generate_rough_dielectric_bsdf_config(
    mesh: lagrange.SurfaceMesh, mat: RoughDielectric
) -> dict[str, Any]:
    mi_config: dict[str, Any] = {
        "type": "roughdielectric",
        "int_ior": mat.int_ior,
        "ext_ior": mat.ext_ior,
        "distribution": mat.distribution,
        "alpha": generate_float_color_texture_config(mesh, mat.alpha),
        "specular_reflectance": mat.specular_reflectance,
        "specular_transmittance": _generate_transmittance_config(
            mat.color, mat.specular_transmittance
        ),
    }
    return mi_config


def generate_hair_bsdf_config(mat: Hair) -> dict[str, Any]:
    azimuthal_roughness = 0.3
    mi_config: dict[str, Any] = {
        "type": "hair",
        "longitudinal_roughness": 0.05,
        "azimuthal_roughness": azimuthal_roughness,
    }
    gradient_colors = [c for c in (mat.root_color, mat.tip_color) if c is not None]
    constant_color = mat.color if not isinstance(mat.color, Texture) else None

    if gradient_colors:
        # The hair BSDF is a single color per shape; a root/tip gradient
        # collapses to the average of its endpoints.
        logger.warning(
            "Mitsuba backend: root/tip hair gradient collapses to a single "
            "averaged color (no per-strand gradient)."
        )
        mi_config["sigma_a"] = {
            "type": "rgb",
            "value": _hair_sigma_a_from_colors(gradient_colors, azimuthal_roughness),
        }
    elif constant_color is not None:
        # A constant color overrides melanin: invert the desired reflectance to
        # a hair absorption coefficient (Chiang et al. 2016 "SigmaAFromReflectance").
        mi_config["sigma_a"] = {
            "type": "rgb",
            "value": _hair_sigma_a_from_colors([constant_color], azimuthal_roughness),
        }
    else:
        if isinstance(mat.color, Texture):
            logger.warning(
                "Mitsuba backend: data-driven Hair color is not supported; "
                "using the melanin color instead."
            )
        mi_config["eumelanin"] = mat.eumelanin
        mi_config["pheomelanin"] = mat.pheomelanin

    if mat.color_variation:
        logger.debug(
            "Mitsuba backend: Hair.color_variation (per-strand) is not supported; "
            "ignoring."
        )
    return mi_config


def _hair_sigma_a_from_colors(
    colors: list[ColorLike], azimuthal_roughness: float
) -> list[float]:
    """Map desired (sRGB) reflectance color(s) to a hair absorption coefficient.

    Uses the Chiang et al. inversion so a hair strand of this absorption renders
    approximately the requested color.  Colors are decoded to linear and
    averaged (a gradient collapses to its mean) before inversion.
    """
    import math

    from ...common.color import srgb_to_linear
    from ...common.to_color import to_color

    linear = [0.0, 0.0, 0.0]
    for color in colors:
        c = to_color(color)
        linear[0] += srgb_to_linear(c.red)
        linear[1] += srgb_to_linear(c.green)
        linear[2] += srgb_to_linear(c.blue)
    linear = [v / len(colors) for v in linear]
    b = azimuthal_roughness
    denom = (
        5.969 - 0.215 * b + 2.532 * b**2 - 10.73 * b**3 + 5.574 * b**4 + 0.245 * b**5
    )
    return [(math.log(max(v, 1e-4)) / denom) ** 2 for v in linear]


def make_material_two_sided(mi_config: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "twosided",
        "material": mi_config,
    }


def make_material_two_sided_split(
    front: dict[str, Any], back: dict[str, Any]
) -> dict[str, Any]:
    """Two-sided BSDF with a different material on each face.

    Mitsuba's ``twosided`` plugin accepts up to two nested BSDFs; insertion
    order picks the front (``brdf[0]``) then the back (``brdf[1]``). The child
    key names are ignored by the loader.
    """
    return {
        "type": "twosided",
        "bsdf_front": front,
        "bsdf_back": back,
    }


def add_bump_map(
    mi_config: dict[str, Any],
    mesh: lagrange.SurfaceMesh,
    bump_map: BumpMap,
    is_primitive: bool,
) -> dict[str, Any]:
    assert "type" in mi_config, "Bump map can only be applied over a single BSDF"
    return {
        "type": "bumpmap",
        "bump_texture": generate_float_color_texture_config(mesh, bump_map.texture),
        "scale": bump_map.scale,
        "bsdf": mi_config,
    }


def add_normal_map(
    mi_config: dict[str, Any],
    mesh: lagrange.SurfaceMesh,
    normal_map: NormalMap,
    is_primitive: bool,
) -> dict[str, Any]:
    assert "type" in mi_config, "Normal map can only be applied over a single BSDF"
    return {
        "type": "normalmap",
        "normalmap": generate_float_color_texture_config(mesh, normal_map.texture),
        "bsdf": mi_config,
    }


def _generate_single_bsdf(
    mesh: lagrange.SurfaceMesh, mat: Material, is_primitive: bool
) -> dict[str, Any]:
    """Build the Mitsuba BSDF dict for a single material (no two-sided wrap)."""
    match mat:
        case Diffuse():
            return generate_diffuse_bsdf_config(mesh, mat, is_primitive)
        case RoughConductor():
            return generate_rough_conductor_bsdf_config(mesh, mat)
        case Conductor():
            return generate_conductor_bsdf_config(mesh, mat)
        case RoughPlastic():
            return generate_rough_plastic_bsdf_config(mesh, mat)
        case Plastic():
            return generate_plastic_bsdf_config(mesh, mat)
        case Principled():
            return generate_principled_bsdf_config(mesh, mat, is_primitive)
        case ThinPrincipled():
            return generate_principled_bsdf_config(mesh, mat, is_primitive, thin=True)
        case RoughDielectric():
            return generate_rough_dielectric_bsdf_config(mesh, mat)
        case ThinDielectric():
            return generate_thin_dielectric_bsdf_config(mesh, mat)
        case Dielectric():
            return generate_dielectric_bsdf_config(mesh, mat)
        case Hair():
            assert not is_primitive
            return generate_hair_bsdf_config(mat)
        case _:
            raise NotImplementedError(f"Unknown material type: {type(mat)}")


def generate_bsdf_config(view: View, is_primitive=False) -> dict[str, Any]:
    assert view.data_frame is not None
    assert view.material_channel is not None
    mesh = view.data_frame.mesh
    mat = view.material_channel
    material_config = _generate_single_bsdf(mesh, mat, is_primitive)

    back = mat.back_side
    if back is not None and is_primitive:
        # Per-primitive colored marks expand into a dict of per-facet/per-point
        # BSDFs; there's no single BSDF to pair a back face with.
        logger.warning(
            "Material.back_side is not supported for per-primitive colored "
            "marks; ignoring it."
        )
        back = None
    if back is not None:
        back_config = _generate_single_bsdf(mesh, back, is_primitive=False)
        material_config = make_material_two_sided_split(material_config, back_config)
    elif mat.two_sided and not isinstance(mat, Dielectric):
        # Dielectrics already shade both faces; twosided rejects transmission.
        material_config = make_material_two_sided(material_config)

    if view.bump_map is not None:
        material_config = add_bump_map(
            material_config, mesh, view.bump_map, is_primitive
        )

    if view.normal_map is not None:
        material_config = add_normal_map(
            material_config, mesh, view.normal_map, is_primitive
        )

    return material_config
