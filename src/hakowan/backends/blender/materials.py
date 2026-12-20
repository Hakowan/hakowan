"""Material, shader and texture-node construction for the Blender backend."""

import hashlib
import sys
import tempfile
from functools import cache
from math import isfinite, sqrt
from pathlib import Path
from typing import Literal

from ...common import logger
from ...common.color import srgb_to_linear, srgb_to_linear_array
from ...common.to_color import to_color
from ...compiler import View
from ...grammar.channel.material import (
    Conductor,
    Dielectric,
    Diffuse,
    Hair,
    Medium,
    Plastic,
    Principled,
    RoughConductor,
    RoughDielectric,
    RoughPlastic,
    ThinDielectric,
    ThinPrincipled,
)
from ...grammar.scale import Attribute
from ...grammar.texture import (
    ScalarField,
    Checkerboard,
    Image,
    Texture,
    Uniform,
)

import numpy as np
import lagrange

import bpy
from ._common import _ensure_nodes


@cache
def _rough_dielectric_osl_bytecode() -> tuple[str, str]:
    """Compile once per process using the OSL compiler bundled with Cycles."""
    import _cycles

    source = """\
shader hakowan_rough_dielectric(
    float Reflectance = 1,
    color Transmittance = 1,
    float Alpha = 0.1,
    float IOR = 1.5,
    string Distribution = "beckmann",
    normal Normal = N,
    output closure color BSDF = 0)
{
    float eta = backfacing() ? 1 / IOR : IOR;
    BSDF = dielectric_bsdf(Normal, vector(0), color(Reflectance), Transmittance,
                           Alpha, Alpha, eta, Distribution);
}
"""
    with tempfile.TemporaryDirectory(prefix="hkw-osl-") as directory:
        osl = Path(directory) / "rough_dielectric.osl"
        oso = osl.with_suffix(".oso")
        osl.write_text(source, encoding="utf-8")
        if not _cycles.osl_compile(str(osl), str(oso)):
            raise RuntimeError(
                "Cycles could not compile Hakowan's rough dielectric shader"
            )
        bytecode = oso.read_bytes()
    digest = hashlib.md5(bytecode, usedforsecurity=False).hexdigest()
    return bytecode.decode("utf-8"), digest


class _MaterialMixin:
    _conductor_colors: dict[str, tuple[float, float, float]] = {
        "Au": (1.0, 0.78, 0.34),
        "Ag": (0.97, 0.96, 0.91),
        "Cu": (0.95, 0.64, 0.54),
        "Al": (0.91, 0.92, 0.92),
        "Fe": (0.56, 0.57, 0.58),
        "Cr": (0.55, 0.55, 0.55),
        "Pt": (0.67, 0.64, 0.59),
        "W": (0.50, 0.50, 0.50),
        "Ti": (0.62, 0.58, 0.54),
        "Ni": (0.66, 0.63, 0.58),
        "V": (0.55, 0.55, 0.55),
        "none": (0.8, 0.8, 0.8),
    }

    # Common IOR values for named Mitsuba dielectric presets.

    _ior_presets: dict[str, float] = {
        "vacuum": 1.0,
        "air": 1.000277,
        "water": 1.333,
        "ice": 1.31,
        "glass": 1.5,
        "bk7": 1.5046,
        "diamond": 2.419,
        "fused_quartz": 1.458,
        "polycarbonate": 1.584,
        "acrylic": 1.49,
        "sodium_chloride": 1.544,
        "amber": 1.55,
        "pet": 1.575,
    }

    def _resolve_ior(self, ior: str | float) -> float:
        """Resolve an IOR value from a string preset name or float."""
        if isinstance(ior, (int, float)):
            return float(ior)
        return self._ior_presets.get(ior, 1.5)

    def _create_material(
        self,
        view: View,
        index: int,
        *,
        color_layer_name: str | None = None,
        color_attribute_type: Literal["GEOMETRY", "INSTANCER"] = "GEOMETRY",
        override_color: tuple[float, float, float, float] | None = None,
        material_suffix: str | None = None,
        uv_layer_name: str | None = None,
    ):
        """Create Blender material from view's material channel.

        Args:
            view: View with material channel.
            index: Material index.
            color_layer_name: If set, use mesh/curve color attribute (ScalarField).
            color_attribute_type: Attribute node domain for ``color_layer_name`` —
                ``"GEOMETRY"`` (per-vertex/face) or ``"INSTANCER"`` (per-instance,
                for geometry-nodes point instances reading a per-point colour).
            override_color: If set, use this RGBA as base color (e.g. per-point).
            material_suffix: Optional suffix for material name (e.g. point index).
            uv_layer_name: If set, use UV layer for texture mapping (Checkerboard).

        Returns:
            Blender material or None.
        """
        if view.material_channel is None:
            return None

        mat_data = view.material_channel
        mat_name = f"material_{index:03d}"
        if material_suffix is not None:
            mat_name = f"{mat_name}_{material_suffix}"
        mat = bpy.data.materials.new(name=mat_name)
        _ensure_nodes(mat)
        nodes = mat.node_tree.nodes
        links = mat.node_tree.links

        # Clear default nodes
        nodes.clear()

        # Hair and thin sheets use dedicated material outputs.
        if (
            isinstance(mat_data, (Hair, ThinDielectric))
            and mat_data.back_side is not None
        ):
            logger.warning(
                f"Blender backend: back_side is ignored for "
                f"{type(mat_data).__name__} front materials."
            )
        if isinstance(mat_data, Hair):
            # A constant RGB color overrides the melanin parametrization. The
            # Cycles hair renderer can't read a per-strand color attribute, so
            # data-driven hair color falls back to melanin (with a warning).
            hair_color_const = self._extract_material_color(mat_data)
            if self._get_scalar_field_color_attr(view) is not None:
                logger.warning(
                    "Blender backend: data-driven (attribute) Hair color is not "
                    "supported by the hair renderer; falling back to the melanin "
                    "color. Use a constant RGB color for fur, or a non-Hair "
                    "material for per-strand data colors."
                )
            return self._create_hair_material(
                mat, mat_data, nodes, links, color_const=hair_color_const
            )
        if isinstance(mat_data, ThinDielectric):
            return self._create_thin_dielectric_material(mat, mat_data, nodes, links)

        # Both faces share the mapped normal, with bump applied over the normal map.
        normal_socket = None
        if uv_layer_name is not None and view.normal_map is not None:
            normal_socket = self._build_normal_map_node(
                view.normal_map, nodes, links, uv_layer_name
            )
        if uv_layer_name is not None and view.bump_map is not None:
            bump_socket = self._build_bump_map_node(
                view.bump_map, nodes, links, uv_layer_name, normal_socket
            )
            if bump_socket is not None:
                normal_socket = bump_socket

        if isinstance(mat_data, Dielectric):
            surface = self._build_dielectric_surface(
                mat_data, nodes, links, normal_socket
            )
        else:
            surface = self._build_front_principled(
                view,
                mat,
                mat_data,
                nodes,
                links,
                normal_socket,
                color_layer_name=color_layer_name,
                color_attribute_type=color_attribute_type,
                override_color=override_color,
                uv_layer_name=uv_layer_name,
            )

        back = mat_data.back_side
        if back is not None:
            back_surface = self._build_back_surface(
                mat, back, nodes, links, normal_socket
            )
            geo = nodes.new(type="ShaderNodeNewGeometry")
            geo.location = (0, -900)
            mix = nodes.new(type="ShaderNodeMixShader")
            mix.location = (300, 0)
            links.new(geo.outputs["Backfacing"], mix.inputs["Fac"])
            links.new(surface, mix.inputs[1])
            links.new(back_surface, mix.inputs[2])
            surface = mix.outputs["Shader"]

        output = nodes.new(type="ShaderNodeOutputMaterial")
        output.location = (600, 0)
        links.new(surface, output.inputs["Surface"])
        if back is not None or mat_data.two_sided:
            mat.use_backface_culling = False
        # back_side only selects a surface; the front material owns the interior.
        if isinstance(mat_data, Dielectric) and mat_data.medium is not None:
            self._apply_dielectric_medium(mat_data.medium, nodes, links, output)
        return mat

    def _build_front_principled(
        self,
        view: View,
        mat,
        mat_data,
        nodes,
        links,
        normal_socket,
        *,
        color_layer_name: str | None,
        color_attribute_type: Literal["GEOMETRY", "INSTANCER"],
        override_color: tuple[float, float, float, float] | None,
        uv_layer_name: str | None,
    ):
        bsdf = nodes.new(type="ShaderNodeBsdfPrincipled")
        bsdf.location = (0, 0)

        # Base color: checkerboard, scalar field, override, or material default.
        checkerboard_tex = self._get_checkerboard_texture(view)
        if checkerboard_tex is not None and uv_layer_name is not None:
            # Create checkerboard shader node network
            checker_node = self._create_checkerboard_shader(
                nodes, links, checkerboard_tex, uv_layer_name
            )
            if checker_node is not None:
                links.new(checker_node.outputs["Color"], bsdf.inputs["Base Color"])
            else:
                # Fallback if checkerboard creation failed
                bsdf.inputs["Base Color"].default_value = (0.8, 0.8, 0.8, 1.0)
        elif (
            image_tex := self._get_image_texture(view)
        ) is not None and uv_layer_name is not None:
            tex_node = self._build_image_texture_node(
                image_tex, nodes, links, uv_layer_name, is_data=False
            )
            if tex_node is not None:
                links.new(tex_node.outputs["Color"], bsdf.inputs["Base Color"])
            else:
                bsdf.inputs["Base Color"].default_value = (0.8, 0.8, 0.8, 1.0)
        elif color_layer_name is not None:
            attr_node = nodes.new(type="ShaderNodeAttribute")
            attr_node.location = (-200, 0)
            attr_node.attribute_type = color_attribute_type
            attr_node.attribute_name = color_layer_name
            links.new(attr_node.outputs["Color"], bsdf.inputs["Base Color"])
        elif override_color is not None:
            bsdf.inputs["Base Color"].default_value = override_color
        else:
            color = self._extract_material_color(mat_data)
            if color is not None:
                bsdf.inputs["Base Color"].default_value = color
            else:
                bsdf.inputs["Base Color"].default_value = (0.8, 0.8, 0.8, 1.0)

        # Configure based on material type (non-color inputs).
        self._apply_bsdf_inputs(
            mat,
            bsdf,
            mat_data,
            warn_unsupported=(color_layer_name is None and override_color is None),
        )

        if normal_socket is not None:
            links.new(normal_socket, bsdf.inputs["Normal"])
        return bsdf.outputs["BSDF"]

    def _apply_bsdf_inputs(self, mat, bsdf, mat_data, *, warn_unsupported: bool):
        """Set the non-color Principled BSDF inputs for a material type.

        Operates on the given ``bsdf`` node so it can configure both the front
        BSDF and a back_side BSDF. ``mat`` is the owning Blender material (used
        only to disable backface culling for inherently two-sided types).
        """
        match mat_data:
            case Diffuse():
                bsdf.inputs["Roughness"].default_value = 1.0
                bsdf.inputs["Metallic"].default_value = 0.0

            case Plastic() | RoughPlastic():
                bsdf.inputs["Roughness"].default_value = 1
                bsdf.inputs["Metallic"].default_value = 0.0
                bsdf.inputs["Coat Weight"].default_value = 1
                bsdf.inputs["Coat IOR"].default_value = 1.49
                if isinstance(mat_data, RoughPlastic):
                    # ``alpha`` is the microfacet roughness of the glossy coat.
                    alpha = (
                        mat_data.alpha
                        if isinstance(mat_data.alpha, (int, float))
                        else 0.1
                    )
                    bsdf.inputs["Coat Roughness"].default_value = float(alpha)
                else:
                    bsdf.inputs["Coat Roughness"].default_value = 0

            case RoughConductor():
                bsdf.inputs["Metallic"].default_value = 1.0
                alpha = (
                    mat_data.alpha if isinstance(mat_data.alpha, (int, float)) else 0.1
                )
                bsdf.inputs["Roughness"].default_value = float(alpha)

            case Conductor():
                bsdf.inputs["Metallic"].default_value = 1.0
                bsdf.inputs["Roughness"].default_value = 0.0

            case ThinDielectric():
                # The dedicated thin-sheet shader handles front materials only.
                bsdf.inputs[
                    "Transmission Weight"
                ].default_value = mat_data.specular_transmittance
                bsdf.inputs["Specular IOR Level"].default_value = (
                    0.5 * mat_data.specular_reflectance
                )
                bsdf.inputs["IOR"].default_value = self._resolve_ior(mat_data.int_ior)
                bsdf.inputs["Roughness"].default_value = 0.0
                bsdf.inputs["Metallic"].default_value = 0.0

            case ThinPrincipled():
                bsdf.inputs["Roughness"].default_value = float(
                    mat_data.roughness
                    if isinstance(mat_data.roughness, (int, float))
                    else 0.5
                )
                bsdf.inputs["Metallic"].default_value = float(
                    mat_data.metallic
                    if isinstance(mat_data.metallic, (int, float))
                    else 0.0
                )
                bsdf.inputs["Transmission Weight"].default_value = mat_data.spec_trans
                bsdf.inputs["IOR"].default_value = mat_data.eta
                mat.use_backface_culling = False

            case Principled():
                bsdf.inputs["Roughness"].default_value = float(
                    mat_data.roughness
                    if isinstance(mat_data.roughness, (int, float))
                    else 0.5
                )
                bsdf.inputs["Metallic"].default_value = float(
                    mat_data.metallic
                    if isinstance(mat_data.metallic, (int, float))
                    else 0.0
                )
                bsdf.inputs["Anisotropic"].default_value = mat_data.anisotropic
                bsdf.inputs["Transmission Weight"].default_value = mat_data.spec_trans
                bsdf.inputs["IOR"].default_value = mat_data.eta
                bsdf.inputs["Sheen Weight"].default_value = mat_data.sheen

            case _:
                if warn_unsupported:
                    logger.warning(
                        f"Material type {type(mat_data)} not fully supported, using default"
                    )

    def _build_back_surface(self, mat, back_mat, nodes, links, normal_socket):
        """Build a back-face shader; textured base colors fall back to gray."""
        if isinstance(back_mat, Dielectric) and not isinstance(
            back_mat, ThinDielectric
        ):
            return self._build_dielectric_surface(
                back_mat, nodes, links, normal_socket, y_offset=-500
            )
        back_bsdf = nodes.new(type="ShaderNodeBsdfPrincipled")
        back_bsdf.location = (0, -500)
        color = self._extract_material_color(back_mat)
        if color is None:
            logger.warning(
                "Blender backend: back_side color is not a uniform color "
                "(textured back faces are not supported); using gray."
            )
            color = (0.8, 0.8, 0.8, 1.0)
        back_bsdf.inputs["Base Color"].default_value = color
        self._apply_bsdf_inputs(mat, back_bsdf, back_mat, warn_unsupported=True)
        if normal_socket is not None:
            links.new(normal_socket, back_bsdf.inputs["Normal"])
        return back_bsdf.outputs["BSDF"]

    def _create_hair_material(
        self,
        mat,
        mat_data: Hair,
        nodes,
        links,
        *,
        color_const: tuple[float, float, float, float] | None = None,
    ):
        """Create a Principled Hair BSDF material.

        A constant ``color_const`` (linear RGBA) uses the ``COLOR``
        parametrization; otherwise the physical ``MELANIN`` parametrization is
        used.

        Args:
            mat: Blender material.
            mat_data: Hair material data.
            nodes: Shader node tree nodes.
            links: Shader node tree links.
            color_const: Constant linear RGBA hair color, or None for melanin.

        Returns:
            Blender material.
        """
        hair_bsdf = nodes.new(type="ShaderNodeBsdfHairPrincipled")
        hair_bsdf.location = (0, 0)

        root_lin = self._extract_color(mat_data.root_color)
        tip_lin = self._extract_color(mat_data.tip_color)
        gradient = root_lin is not None or tip_lin is not None
        variation = float(mat_data.color_variation or 0.0)

        if gradient or color_const is not None:
            hair_bsdf.parametrization = "COLOR"
            fallback = color_const or (0.1, 0.05, 0.02, 1.0)
            # Base color: a root->tip gradient (Hair Info intercept) or a constant.
            color_socket = None
            if gradient:
                color_socket = self._hair_gradient_color(
                    nodes,
                    links,
                    root_lin or tip_lin or fallback,
                    tip_lin or root_lin or fallback,
                )
            # Per-strand brightness jitter driven by Hair Info random.
            if variation > 0.0:
                if color_socket is None:
                    rgb = nodes.new(type="ShaderNodeRGB")
                    rgb.location = (-600, -200)
                    rgb.outputs[0].default_value = color_const
                    color_socket = rgb.outputs[0]
                color_socket = self._hair_color_variation(
                    nodes, links, color_socket, variation
                )
            if color_socket is not None:
                links.new(color_socket, hair_bsdf.inputs["Color"])
            else:
                hair_bsdf.inputs["Color"].default_value = color_const
        else:
            # Physical melanin concentration parametrization.
            hair_bsdf.parametrization = "MELANIN"
            hair_bsdf.inputs["Melanin"].default_value = mat_data.eumelanin / 8.0
            hair_bsdf.inputs["Melanin Redness"].default_value = (
                mat_data.pheomelanin / (mat_data.eumelanin + mat_data.pheomelanin)
                if (mat_data.eumelanin + mat_data.pheomelanin) > 0
                else 0.5
            )
            if variation > 0.0 and "Random Color" in hair_bsdf.inputs:
                hair_bsdf.inputs["Random Color"].default_value = min(1.0, variation)

        hair_bsdf.inputs["Roughness"].default_value = 0.3
        hair_bsdf.inputs["Coat"].default_value = 0.0

        output = nodes.new(type="ShaderNodeOutputMaterial")
        output.location = (300, 0)
        links.new(hair_bsdf.outputs["BSDF"], output.inputs["Surface"])

        return mat

    def _hair_gradient_color(self, nodes, links, root_rgba, tip_rgba):
        """A root->tip hair color gradient: Hair Info intercept -> color ramp.

        Returns the ramp's Color output socket.
        """
        hair_info = nodes.new(type="ShaderNodeHairInfo")
        hair_info.location = (-800, 200)
        ramp = nodes.new(type="ShaderNodeValToRGB")
        ramp.location = (-560, 200)
        ramp.color_ramp.elements[0].color = tuple(root_rgba)
        ramp.color_ramp.elements[1].color = tuple(tip_rgba)
        links.new(hair_info.outputs["Intercept"], ramp.inputs["Fac"])
        return ramp.outputs["Color"]

    def _hair_color_variation(self, nodes, links, color_socket, variation: float):
        """Per-strand random brightness jitter of ``color_socket``.

        Maps the Hair Info per-strand random value to a brightness multiplier in
        ``[1 - variation, 1 + variation]`` and applies it via a Hue/Saturation/
        Value node.  Returns the varied Color output socket.
        """
        hair_info = nodes.new(type="ShaderNodeHairInfo")
        hair_info.location = (-800, -160)
        map_range = nodes.new(type="ShaderNodeMapRange")
        map_range.location = (-560, -160)
        map_range.inputs["From Min"].default_value = 0.0
        map_range.inputs["From Max"].default_value = 1.0
        map_range.inputs["To Min"].default_value = max(0.0, 1.0 - variation)
        map_range.inputs["To Max"].default_value = 1.0 + variation
        links.new(hair_info.outputs["Random"], map_range.inputs["Value"])
        hue_sat = nodes.new(type="ShaderNodeHueSaturation")
        hue_sat.location = (-320, 0)
        links.new(color_socket, hue_sat.inputs["Color"])
        links.new(map_range.outputs["Result"], hue_sat.inputs["Value"])
        return hue_sat.outputs["Color"]

    def _build_dielectric_surface(
        self, mat_data: Dielectric, nodes, links, normal_socket, *, y_offset: int = 0
    ):
        ior = self._resolve_ior(mat_data.int_ior) / self._resolve_ior(mat_data.ext_ior)
        base_tint = self._extract_color(mat_data.color) or (1.0, 1.0, 1.0, 1.0)
        tint = tuple(
            channel * mat_data.specular_transmittance for channel in base_tint[:3]
        )
        reflectance = mat_data.specular_reflectance
        if isinstance(mat_data, RoughDielectric):
            alpha = mat_data.alpha if isinstance(mat_data.alpha, (int, float)) else 0.1
            scene = bpy.context.scene
            # OSL and Dr.Jit use incompatible LLVM JITs on macOS.
            if (
                scene.render.engine == "CYCLES"
                and scene.cycles.device == "CPU"
                and bpy.app.build_options.cycles_osl
                and not (sys.platform == "darwin" and "drjit" in sys.modules)
            ):
                # Embed bytecode and declare sockets without the script editor's
                # optional oslquery module, which headless bpy may not ship.
                bytecode, digest = _rough_dielectric_osl_bytecode()
                glass = nodes.new(type="ShaderNodeScript")
                glass.label = "Rough Dielectric"
                glass.location = (0, y_offset)
                glass.mode = "INTERNAL"
                glass.bytecode = bytecode
                glass.bytecode_hash = digest
                for kind, name, value in (
                    ("Float", "Reflectance", reflectance),
                    ("Color", "Transmittance", (*tint, 1.0)),
                    ("Float", "Alpha", alpha),
                    ("Float", "IOR", ior),
                    ("String", "Distribution", mat_data.distribution),
                ):
                    glass.inputs.new(f"NodeSocket{kind}", name).default_value = value
                if normal_socket is not None:
                    links.new(
                        normal_socket, glass.inputs.new("NodeSocketVector", "Normal")
                    )
                scene.cycles.shading_system = True
                return glass.outputs.new("NodeSocketShader", "BSDF")

            # Principled squares Roughness for alpha and takes sqrt(Base Color) for tint.
            glass = nodes.new(type="ShaderNodeBsdfPrincipled")
            glass.location = (0, y_offset)
            glass.distribution = "GGX"
            glass.inputs["IOR"].default_value = ior
            glass.inputs["Roughness"].default_value = sqrt(max(alpha, 0.0))
            glass.inputs["Transmission Weight"].default_value = 1.0
            glass.inputs["Base Color"].default_value = (
                *(min(max(channel, 0.0), 1.0) ** 2 for channel in tint),
                1.0,
            )
            glass.inputs["Specular Tint"].default_value = (
                reflectance,
                reflectance,
                reflectance,
                1.0,
            )
            if normal_socket is not None:
                links.new(normal_socket, glass.inputs["Normal"])
            return glass.outputs["BSDF"]

        refraction = nodes.new(type="ShaderNodeBsdfRefraction")
        refraction.location = (-200, y_offset + 120)
        refraction.distribution = "BECKMANN"
        refraction.inputs["Color"].default_value = (*tint, 1.0)
        refraction.inputs["Roughness"].default_value = 0.0
        refraction.inputs["IOR"].default_value = ior

        glossy = nodes.new(type="ShaderNodeBsdfGlossy")
        glossy.location = (-200, y_offset - 120)
        glossy.distribution = "BECKMANN"
        glossy.inputs["Color"].default_value = (
            reflectance,
            reflectance,
            reflectance,
            1.0,
        )
        glossy.inputs["Roughness"].default_value = 0.0

        fresnel = nodes.new(type="ShaderNodeFresnel")
        fresnel.location = (-400, y_offset)
        fresnel.inputs["IOR"].default_value = ior
        if normal_socket is not None:
            links.new(normal_socket, refraction.inputs["Normal"])
            links.new(normal_socket, glossy.inputs["Normal"])
            links.new(normal_socket, fresnel.inputs["Normal"])

        mix = nodes.new(type="ShaderNodeMixShader")
        mix.location = (0, y_offset)
        links.new(fresnel.outputs["Fac"], mix.inputs["Fac"])
        links.new(refraction.outputs["BSDF"], mix.inputs[1])
        links.new(glossy.outputs["BSDF"], mix.inputs[2])
        return mix.outputs["Shader"]

    def _apply_dielectric_medium(self, medium: Medium, nodes, links, output) -> None:
        albedo = to_color(medium.albedo)
        if albedo.red != 0.0 or albedo.green != 0.0 or albedo.blue != 0.0:
            logger.warning(
                "Blender backend: dielectric medium scattering is unsupported; "
                "set albedo=0 to use absorption only."
            )
            return

        coefficients = medium.sigma_t if medium.sigma_t is not None else 1.0
        if isinstance(coefficients, (int, float)):
            coefficients = (coefficients,) * 3
        if len(coefficients) != 3 or any(
            not isfinite(value) or value < 0.0 for value in coefficients
        ):
            logger.warning(
                "Blender backend: invalid dielectric medium sigma_t; ignoring medium."
            )
            return

        # Cycles integrates (1 - Color) * Density over the ray length in scene units.
        peak = max(coefficients)
        density = peak * medium.scale
        if density <= 0.0:
            return
        absorption = nodes.new(type="ShaderNodeVolumeAbsorption")
        absorption.inputs["Color"].default_value = (
            *(1.0 - value / peak for value in coefficients),
            1.0,
        )
        absorption.inputs["Density"].default_value = density
        links.new(absorption.outputs["Volume"], output.inputs["Volume"])

    def _create_thin_dielectric_material(
        self, mat, mat_data: ThinDielectric, nodes, links
    ):
        """Create a thin sheet with Fresnel reflection and tinted straight-through transmission."""
        ior = self._resolve_ior(mat_data.int_ior) / self._resolve_ior(mat_data.ext_ior)
        base_tint = self._extract_color(mat_data.color) or (1.0, 1.0, 1.0, 1.0)
        tint = tuple(
            channel * mat_data.specular_transmittance for channel in base_tint[:3]
        )

        transparent = nodes.new(type="ShaderNodeBsdfTransparent")
        transparent.location = (-200, 120)
        transparent.inputs["Color"].default_value = (*tint, 1.0)

        glossy = nodes.new(type="ShaderNodeBsdfGlossy")
        glossy.location = (-200, -120)
        glossy.inputs["Color"].default_value = (
            mat_data.specular_reflectance,
            mat_data.specular_reflectance,
            mat_data.specular_reflectance,
            1.0,
        )
        glossy.inputs["Roughness"].default_value = 0.0

        geometry = nodes.new(type="ShaderNodeNewGeometry")
        geometry.location = (-1000, 0)
        face_ior = nodes.new(type="ShaderNodeMix")
        face_ior.data_type = "FLOAT"
        face_ior.location = (-800, 0)
        face_ior.inputs["A"].default_value = ior
        face_ior.inputs["B"].default_value = 1.0 / ior
        links.new(geometry.outputs["Backfacing"], face_ior.inputs["Factor"])

        fresnel = nodes.new(type="ShaderNodeFresnel")
        fresnel.location = (-600, 0)
        links.new(face_ior.outputs["Result"], fresnel.inputs["IOR"])

        twice_fresnel = nodes.new(type="ShaderNodeMath")
        twice_fresnel.operation = "MULTIPLY"
        twice_fresnel.location = (-400, 100)
        links.new(fresnel.outputs["Fac"], twice_fresnel.inputs[0])
        twice_fresnel.inputs[1].default_value = 2.0

        one_plus_fresnel = nodes.new(type="ShaderNodeMath")
        one_plus_fresnel.operation = "ADD"
        one_plus_fresnel.location = (-400, -100)
        links.new(fresnel.outputs["Fac"], one_plus_fresnel.inputs[0])
        one_plus_fresnel.inputs[1].default_value = 1.0

        sheet_reflectance = nodes.new(type="ShaderNodeMath")
        sheet_reflectance.operation = "DIVIDE"
        sheet_reflectance.location = (-200, 0)
        links.new(twice_fresnel.outputs["Value"], sheet_reflectance.inputs[0])
        links.new(one_plus_fresnel.outputs["Value"], sheet_reflectance.inputs[1])

        mix = nodes.new(type="ShaderNodeMixShader")
        mix.location = (0, 0)
        links.new(sheet_reflectance.outputs["Value"], mix.inputs["Fac"])
        links.new(transparent.outputs["BSDF"], mix.inputs[1])
        links.new(glossy.outputs["BSDF"], mix.inputs[2])

        output = nodes.new(type="ShaderNodeOutputMaterial")
        output.location = (200, 0)
        mat["_hakowan_callout_occluder"] = float(
            mat_data.specular_reflectance
        ) > 0.0 or all(channel == 0.0 for channel in tint)
        links.new(mix.outputs["Shader"], output.inputs["Surface"])
        mat.use_backface_culling = False
        return mat

    def _create_checkerboard_shader(
        self, nodes, links, checkerboard_tex: Checkerboard, uv_layer_name: str
    ):
        """Create a checkerboard shader node network.

        Args:
            nodes: Shader node tree nodes.
            links: Shader node tree links.
            checkerboard_tex: Checkerboard texture configuration.
            uv_layer_name: Name of the UV layer to use.

        Returns:
            Output node that provides the checkerboard color, or None if failed.
        """
        # UV Map node
        uv_node = nodes.new(type="ShaderNodeUVMap")
        uv_node.location = (-800, 0)
        uv_node.uv_map = uv_layer_name

        # Mapping node for scaling
        mapping_node = nodes.new(type="ShaderNodeMapping")
        mapping_node.location = (-600, 0)
        mapping_node.inputs["Scale"].default_value = (
            float(checkerboard_tex.size),
            float(checkerboard_tex.size),
            1.0,
        )
        links.new(uv_node.outputs["UV"], mapping_node.inputs["Vector"])

        # Checker Texture node
        checker_node = nodes.new(type="ShaderNodeTexChecker")
        checker_node.location = (-400, 0)
        checker_node.inputs["Scale"].default_value = 1.0  # Scale is handled by mapping
        links.new(mapping_node.outputs["Vector"], checker_node.inputs["Vector"])

        # Extract colors from texture1 and texture2
        color1 = self._texture_to_color(checkerboard_tex.texture1)
        color2 = self._texture_to_color(checkerboard_tex.texture2)

        # Set checker colors
        if color1 is not None:
            checker_node.inputs["Color1"].default_value = color1
        if color2 is not None:
            checker_node.inputs["Color2"].default_value = color2

        return checker_node

    def _texture_to_color(self, texture) -> tuple[float, float, float, float] | None:
        """Convert a TextureLike to an RGBA color.

        Args:
            texture: Texture or color value.

        Returns:
            RGBA tuple or None if cannot be converted.
        """
        if isinstance(texture, Uniform):
            return self._extract_color(texture.color)
        elif isinstance(texture, (str, int, float, list, tuple)):
            return self._extract_color(texture)
        else:
            # Cannot convert complex textures like ScalarField or nested Checkerboard
            logger.warning(
                f"Cannot convert texture type {type(texture)} to color for checkerboard"
            )
            return None

    def _extract_material_color(
        self, mat_data
    ) -> tuple[float, float, float, float] | None:
        """Extract base color from any supported material type.

        Args:
            mat_data: Material channel data.

        Returns:
            RGBA tuple or None.
        """
        match mat_data:
            case Diffuse():
                return self._extract_color(mat_data.reflectance)
            case Plastic() | RoughPlastic():
                return self._extract_color(mat_data.diffuse_reflectance)
            case Principled() | ThinPrincipled():
                return self._extract_color(mat_data.color)
            case Hair():
                # None when color is unset (melanin mode) or a data texture.
                return self._extract_color(mat_data.color)
            case RoughConductor() | Conductor():
                name = mat_data.material
                rgb = self._conductor_colors.get(name, (0.8, 0.8, 0.8))
                # Presets are sRGB approximations; decode to linear like the
                # other backends.
                return (
                    srgb_to_linear(rgb[0]),
                    srgb_to_linear(rgb[1]),
                    srgb_to_linear(rgb[2]),
                    1.0,
                )
            case ThinDielectric():
                return (1.0, 1.0, 1.0, 1.0)
            case _:
                return None

    def _extract_color(self, color_data) -> tuple[float, float, float, float] | None:
        """Extract a linear RGBA color from various color representations.

        hakowan colors (names / hex / floats / tuples) are sRGB-encoded; Blender's
        Principled ``Base Color`` expects linear RGB, so decode here to match the
        Mitsuba and WebGL backends.

        Args:
            color_data: Color data (str, number, tuple, or texture).

        Returns:
            Linear RGBA tuple or None.
        """
        alpha = 1.0
        if isinstance(color_data, str):
            c = to_color(color_data)
            rgb = (c.red, c.green, c.blue)
        elif isinstance(color_data, (int, float)):
            rgb = (color_data, color_data, color_data)
        elif isinstance(color_data, (list, tuple)) and len(color_data) in (3, 4):
            rgb = (color_data[0], color_data[1], color_data[2])
            if len(color_data) == 4:
                alpha = float(color_data[3])
        else:
            # Texture types (e.g. ScalarField) are handled via mesh color attributes
            return None
        return (
            srgb_to_linear(float(rgb[0])),
            srgb_to_linear(float(rgb[1])),
            srgb_to_linear(float(rgb[2])),
            alpha,
        )

    def _get_scalar_field_color_attr(self, view: View):
        """If the view's material uses a ScalarField color, return (attr_name, element_type).

        Returns:
            (attr_name, element_type) from the mesh, or None if not a scalar field color.
        """
        if view.material_channel is None or view.data_frame is None:
            return None
        mat_data = view.material_channel
        mesh = view.data_frame.mesh

        def check(tex):
            if isinstance(tex, ScalarField):
                if not isinstance(tex.data, Attribute) or not getattr(
                    tex.data, "_internal_color_field", None
                ):
                    return None
                name = tex.data._internal_color_field
                if not mesh.has_attribute(name):
                    return None
                attr = mesh.attribute(name)
                return (name, attr.element_type)
            return None

        match mat_data:
            case Diffuse():
                out = check(mat_data.reflectance)
            case Plastic() | RoughPlastic():
                out = check(mat_data.diffuse_reflectance)
            case Principled() | ThinPrincipled():
                out = check(mat_data.color)
            case Hair():
                out = check(mat_data.color)
            case _:
                out = None
        return out

    def _get_checkerboard_texture(self, view: View):
        """If the view's material uses a Checkerboard texture, return the texture.

        Returns:
            Checkerboard texture or None.
        """
        if view.material_channel is None or view.data_frame is None:
            return None
        mat_data = view.material_channel

        def check(tex):
            if isinstance(tex, Checkerboard):
                return tex
            return None

        match mat_data:
            case Diffuse():
                return check(mat_data.reflectance)
            case Plastic() | RoughPlastic():
                return check(mat_data.diffuse_reflectance)
            case Principled() | ThinPrincipled():
                return check(mat_data.color)
            case _:
                return None

    def _get_image_texture(self, view: View) -> Image | None:
        """Return the material's reflectance/color ``Image`` texture, or None."""
        if view.material_channel is None:
            return None
        mat_data = view.material_channel

        def check(tex):
            return tex if isinstance(tex, Image) else None

        match mat_data:
            case Diffuse():
                return check(mat_data.reflectance)
            case Plastic() | RoughPlastic():
                return check(mat_data.diffuse_reflectance)
            case Principled() | ThinPrincipled():
                return check(mat_data.color)
            case _:
                return None

    def _resolve_uv_attr_name(self, view: View) -> str | None:
        """Internal name of the UV attribute used by any UV-bearing texture.

        Checks the base-color Checkerboard/Image plus the normal/bump map
        textures (the compiler stores the resolved UV on ``texture._uv``).
        Returns the first available, or None.
        """
        candidates: list = []
        cb = self._get_checkerboard_texture(view)
        if cb is not None:
            candidates.append(cb)
        img = self._get_image_texture(view)
        if img is not None:
            candidates.append(img)
        for channel in (view.normal_map, view.bump_map):
            if channel is not None and isinstance(channel.texture, Texture):
                candidates.append(channel.texture)
        for tex in candidates:
            uv = getattr(tex, "_uv", None)
            if isinstance(uv, Attribute) and uv._internal_name is not None:
                return uv._internal_name
        return None

    def _load_blender_image(self, image: Image, *, is_data: bool):
        """Load an ``Image`` texture into a Blender image datablock.

        Applies the texture's ``saturation`` / ``whiteness`` adjustments via PIL
        when non-default, and sets the colour space ("Non-Color" for raw/data
        images such as normal and bump maps; "sRGB" otherwise).
        """
        from pathlib import Path as _Path

        path = str(_Path(image.filename).resolve())
        if image.saturation != 1.0 or image.whiteness != 0.0:
            import tempfile
            from PIL import Image as PILImage, ImageEnhance

            img = PILImage.open(path).convert("RGBA")
            if image.saturation != 1.0:
                img = ImageEnhance.Color(img).enhance(image.saturation)
            if image.whiteness != 0.0:
                white = PILImage.new("RGBA", img.size, (255, 255, 255, 255))
                img = PILImage.blend(img, white, alpha=image.whiteness)
            tmp = tempfile.mktemp(suffix=".png")
            img.save(tmp)
            path = tmp
        bimg = bpy.data.images.load(path)
        bimg.colorspace_settings.name = (
            "Non-Color" if (is_data or image.raw) else "sRGB"
        )
        return bimg

    def _build_image_texture_node(
        self,
        image: Image,
        nodes,
        links,
        uv_layer_name: str,
        *,
        is_data: bool,
        y: int = 0,
    ):
        """Create a UV-mapped ``ShaderNodeTexImage`` node, or None on failure."""
        try:
            bimg = self._load_blender_image(image, is_data=is_data)
        except Exception as e:  # pragma: no cover - bad path / unreadable image
            logger.warning(
                f"Blender backend: failed to load image '{image.filename}': {e}"
            )
            return None
        uv_node = nodes.new(type="ShaderNodeUVMap")
        uv_node.location = (-800, y)
        uv_node.uv_map = uv_layer_name
        tex_node = nodes.new(type="ShaderNodeTexImage")
        tex_node.location = (-600, y)
        tex_node.image = bimg
        links.new(uv_node.outputs["UV"], tex_node.inputs["Vector"])
        return tex_node

    def _build_normal_map_node(self, normal_map, nodes, links, uv_layer_name: str):
        """Build a normal-map node chain; return its ``Normal`` output socket."""
        tex = normal_map.texture
        if not isinstance(tex, Image):
            logger.warning(
                f"Blender backend: NormalMap.texture type {type(tex).__name__} "
                "not supported (only Image is wired)."
            )
            return None
        tex_node = self._build_image_texture_node(
            tex, nodes, links, uv_layer_name, is_data=True, y=-400
        )
        if tex_node is None:
            return None
        nm = nodes.new(type="ShaderNodeNormalMap")
        nm.location = (-400, -400)
        nm.uv_map = uv_layer_name
        links.new(tex_node.outputs["Color"], nm.inputs["Color"])
        return nm.outputs["Normal"]

    def _build_bump_map_node(
        self, bump_map, nodes, links, uv_layer_name: str, base_normal_socket
    ):
        """Build a bump node chain; return its ``Normal`` output socket.

        ``base_normal_socket`` (e.g. from a normal map) is fed into the bump
        node's ``Normal`` input so the two compose.
        """
        tex = bump_map.texture
        if not isinstance(tex, Image):
            logger.warning(
                f"Blender backend: BumpMap.texture type {type(tex).__name__} "
                "not supported (only Image is wired)."
            )
            return None
        tex_node = self._build_image_texture_node(
            tex, nodes, links, uv_layer_name, is_data=True, y=-700
        )
        if tex_node is None:
            return None
        bump = nodes.new(type="ShaderNodeBump")
        bump.location = (-400, -700)
        bump.inputs["Strength"].default_value = 1.0
        bump.inputs["Distance"].default_value = float(bump_map.scale)
        links.new(tex_node.outputs["Color"], bump.inputs["Height"])
        if base_normal_socket is not None:
            links.new(base_normal_socket, bump.inputs["Normal"])
        return bump.outputs["Normal"]

    def _copy_mesh_color_to_blender(
        self,
        lagrange_mesh,
        bpy_mesh,
        attr_name: str,
        element_type,
        color_layer_name: str = "Color",
    ):
        """Copy Lagrange mesh color attribute to a Blender mesh color attribute."""
        attr = lagrange_mesh.attribute(attr_name)
        data = np.asarray(attr.data)
        if data.ndim == 2 and data.shape[1] >= 3:
            colors = (
                data[:, :4]
                if data.shape[1] >= 4
                else np.column_stack([data[:, :3], np.ones(len(data))])
            )
        else:
            return

        # hakowan bakes colors in sRGB; Blender FLOAT_COLOR attributes are
        # linear, so decode the RGB channels (leave alpha untouched).
        colors = colors.copy()
        colors[:, :3] = srgb_to_linear_array(colors[:, :3])

        if element_type == lagrange.AttributeElement.Vertex:
            bpy_mesh.color_attributes.new(
                name=color_layer_name,
                type="FLOAT_COLOR",
                domain="POINT",
            )
            layer = bpy_mesh.color_attributes[color_layer_name]
            if len(colors) != len(layer.data):
                logger.warning(
                    f"Color attribute '{attr_name}' has {len(colors)} entries but "
                    f"Blender mesh has {len(layer.data)} vertices; truncating to the shorter length."
                )
            for i, c in enumerate(colors[: len(layer.data)]):
                layer.data[i].color = (
                    float(c[0]),
                    float(c[1]),
                    float(c[2]),
                    float(c[3]),
                )
        elif element_type == lagrange.AttributeElement.Facet:
            bpy_mesh.color_attributes.new(
                name=color_layer_name,
                type="FLOAT_COLOR",
                domain="CORNER",
            )
            layer = bpy_mesh.color_attributes[color_layer_name]
            loop_idx = 0
            for face in bpy_mesh.polygons:
                c = colors[face.index]
                for _ in range(face.loop_total):
                    if loop_idx < len(layer.data):
                        layer.data[loop_idx].color = (
                            float(c[0]),
                            float(c[1]),
                            float(c[2]),
                            float(c[3]),
                        )
                    loop_idx += 1
        else:
            logger.warning(
                f"Blender backend: unsupported color element type {element_type}"
            )

    def _copy_mesh_uv_to_blender(
        self,
        lagrange_mesh,
        bpy_mesh,
        attr_name: str,
        uv_layer_name: str = "UVMap",
    ):
        """Copy Lagrange mesh UV attribute to a Blender mesh UV map.

        Args:
            lagrange_mesh: Lagrange mesh with UV attribute.
            bpy_mesh: Blender mesh to copy UV data into.
            attr_name: Name of the UV attribute in the Lagrange mesh.
            uv_layer_name: Name of the UV layer to create in Blender.
        """
        if not lagrange_mesh.has_attribute(attr_name):
            logger.warning(f"UV attribute '{attr_name}' not found in mesh")
            return

        # Create UV layer
        if uv_layer_name not in bpy_mesh.uv_layers:
            bpy_mesh.uv_layers.new(name=uv_layer_name)
        uv_layer = bpy_mesh.uv_layers[uv_layer_name]

        # Handle indexed attributes (common after compilation/finalization)
        if lagrange_mesh.is_attribute_indexed(attr_name):
            indexed_attr = lagrange_mesh.indexed_attribute(attr_name)
            uv_values = np.asarray(indexed_attr.values.data)
            uv_indices = np.asarray(indexed_attr.indices.data)

            # UV values should be 2D (N x 2)
            if uv_values.ndim != 2 or uv_values.shape[1] < 2:
                logger.warning(
                    f"UV attribute '{attr_name}' has invalid shape: {uv_values.shape}"
                )
                return

            # Indexed UVs: expand using indices to corner UVs
            for i, idx in enumerate(uv_indices.flat):
                if i < len(uv_layer.data) and idx < len(uv_values):
                    uv_layer.data[i].uv = (
                        float(uv_values[idx, 0]),
                        float(uv_values[idx, 1]),
                    )
        else:
            # Handle non-indexed attributes
            attr = lagrange_mesh.attribute(attr_name)
            uv_data = np.asarray(attr.data)

            # UV data should be 2D (N x 2)
            if uv_data.ndim != 2 or uv_data.shape[1] < 2:
                logger.warning(
                    f"UV attribute '{attr_name}' has invalid shape: {uv_data.shape}"
                )
                return

            element_type = attr.element_type

            if element_type == lagrange.AttributeElement.Vertex:
                # Vertex UVs: expand to corner UVs
                for poly in bpy_mesh.polygons:
                    for loop_idx in poly.loop_indices:
                        loop = bpy_mesh.loops[loop_idx]
                        vertex_idx = loop.vertex_index
                        if vertex_idx < len(uv_data):
                            uv_layer.data[loop_idx].uv = (
                                float(uv_data[vertex_idx, 0]),
                                float(uv_data[vertex_idx, 1]),
                            )
            elif element_type == lagrange.AttributeElement.Corner:
                # Corner/loop UVs: direct mapping
                for i, uv in enumerate(uv_data):
                    if i < len(uv_layer.data):
                        uv_layer.data[i].uv = (float(uv[0]), float(uv[1]))
            else:
                logger.warning(
                    f"Blender backend: unsupported UV element type {element_type}"
                )
