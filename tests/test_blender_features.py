"""Tests for newly added Blender backend features.

Covers the camera fixes (up vector, orthographic, ThinLens DOF, fov_axis) and
the image-based texture channels (Image base color, normal map, bump map) that
were previously missing/ignored.
"""

from __future__ import annotations

import os
import sys
import tempfile

import numpy as np
import pytest

if sys.platform == "win32" and os.environ.get("CI") == "true":
    pytest.skip("bpy crashes on Windows CI runners", allow_module_level=True)

bpy = pytest.importorskip("bpy")
import lagrange
from PIL import Image as PILImage

import hakowan as hkw
import hakowan.setup.sensor as S
from hakowan.backends.blender.render import BlenderBackend
from hakowan.common.color import srgb_to_linear_array


# --------------------------------------------------------------------------- #
# Camera                                                                       #
# --------------------------------------------------------------------------- #


def _setup_camera(sensor, width=400, height=300):
    config = hkw.config()
    config.sensor = sensor
    config.film.width = width
    config.film.height = height
    backend = BlenderBackend()
    backend._clear_scene()
    backend._setup_camera(config)
    cam = bpy.context.scene.camera
    bpy.context.view_layer.update()
    return cam, cam.data


class TestCamera:
    def test_up_vector_honored(self):
        # Camera on -Y looking at origin with up=+Z (a z-up configuration).
        cam, _ = _setup_camera(
            S.Perspective(location=[0, -5, 0], target=[0, 0, 0], up=[0, 0, 1])
        )
        R = cam.matrix_world.to_3x3()
        world_up = np.array(R @ __import__("mathutils").Vector((0, 1, 0)))
        world_fwd = np.array(R @ __import__("mathutils").Vector((0, 0, -1)))
        assert np.allclose(world_up, [0, 0, 1], atol=1e-4)
        assert np.allclose(world_fwd, [0, 1, 0], atol=1e-4)  # toward target

    def test_clip_planes(self):
        _, cd = _setup_camera(S.Perspective(near_clip=0.5, far_clip=42.0))
        assert cd.clip_start == pytest.approx(0.5)
        assert cd.clip_end == pytest.approx(42.0)

    def test_orthographic(self):
        _, cd = _setup_camera(S.Orthographic())
        assert cd.type == "ORTHO"
        assert cd.ortho_scale == pytest.approx(2.0)

    def test_thinlens_enables_dof(self):
        _, cd = _setup_camera(S.ThinLens(aperture_radius=0.1, focus_distance=3.0))
        assert cd.type == "PERSP"
        assert cd.dof.use_dof is True
        assert cd.dof.focus_distance == pytest.approx(3.0)
        # radius 0.1 -> f/2.8 per the documented mapping.
        assert cd.dof.aperture_fstop == pytest.approx(2.8, rel=1e-3)

    def test_fov_axis_x_and_y(self):
        # 400x300 (width > height).
        _, cd = _setup_camera(S.Perspective(fov_axis="x"))
        assert cd.sensor_fit == "HORIZONTAL"
        _, cd = _setup_camera(S.Perspective(fov_axis="y"))
        assert cd.sensor_fit == "VERTICAL"
        # "smaller" with width>height -> the shorter axis is vertical.
        _, cd = _setup_camera(S.Perspective(fov_axis="smaller"))
        assert cd.sensor_fit == "VERTICAL"
        _, cd = _setup_camera(S.Perspective(fov_axis="larger"))
        assert cd.sensor_fit == "HORIZONTAL"


def test_annotation_geometry_raycast_respects_pixel_aspect(monkeypatch):
    from hakowan.backends.blender.render import _world_geometry_at

    camera, _ = _setup_camera(
        S.Perspective(location=[0, 0, 4], target=[0, 0, 0], up=[0, 1, 0]),
        width=100,
        height=100,
    )
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, 0, 0))
    scene = bpy.context.scene
    monkeypatch.setattr(scene.render, "pixel_aspect_x", 2.0)
    monkeypatch.setattr(scene.render, "pixel_aspect_y", 1.0)
    projection = camera.calc_matrix_camera(
        bpy.context.evaluated_depsgraph_get(),
        x=100,
        y=100,
        scale_x=scene.render.pixel_aspect_x,
        scale_y=scene.render.pixel_aspect_y,
    )

    geometry_at = _world_geometry_at(camera, projection, (100, 100))

    assert geometry_at(50, 50)
    assert not geometry_at(0, 0)


@pytest.mark.parametrize(
    ("near_clip", "far_clip", "plane_z"),
    [(0.5, 100.0, 3.8), (0.01, 5.0, -2.0)],
)
def test_callout_raycast_respects_camera_clip_planes(
    monkeypatch, near_clip, far_clip, plane_z
):
    from hakowan.backends.blender.render import BlenderBackend, _world_geometry_at

    backend = BlenderBackend()
    backend._clear_scene()
    camera, _ = _setup_camera(
        S.Perspective(
            location=[0, 0, 4],
            target=[0, 0, 0],
            up=[0, 1, 0],
            near_clip=near_clip,
            far_clip=far_clip,
        ),
        width=100,
        height=100,
    )
    scene = bpy.context.scene
    monkeypatch.setattr(scene.render, "pixel_aspect_x", 1.0)
    monkeypatch.setattr(scene.render, "pixel_aspect_y", 1.0)
    bpy.ops.mesh.primitive_plane_add(size=20.0, location=(0.0, 0.0, plane_z))
    projection = camera.calc_matrix_camera(
        bpy.context.evaluated_depsgraph_get(), x=100, y=100, scale_x=1.0, scale_y=1.0
    )

    assert not _world_geometry_at(camera, projection, (100, 100))(50, 50)


def test_callout_raycast_skips_fully_transparent_thin_glass(monkeypatch):
    from hakowan.backends.blender.render import BlenderBackend, _world_geometry_at

    backend = BlenderBackend()
    backend._clear_scene()
    camera, _ = _setup_camera(
        S.Perspective(location=[0, 0, 4], target=[0, 0, 0], up=[0, 1, 0]),
        width=100,
        height=100,
    )
    scene = bpy.context.scene
    monkeypatch.setattr(scene.render, "pixel_aspect_x", 1.0)
    monkeypatch.setattr(scene.render, "pixel_aspect_y", 1.0)
    bpy.ops.mesh.primitive_plane_add(size=20.0, location=(0.0, 0.0, 0.0))
    plane = bpy.context.object
    material = bpy.data.materials.new("transparent thin dielectric")
    material.node_tree.nodes.clear()
    backend._create_thin_dielectric_material(
        material,
        hkw.material.ThinDielectric(specular_reflectance=0.0, color="#00ff00"),
        material.node_tree.nodes,
        material.node_tree.links,
    )
    nodes = material.node_tree.nodes
    transparent = next(node for node in nodes if node.type == "BSDF_TRANSPARENT")
    glossy = next(
        node for node in nodes if node.type in {"BSDF_GLOSSY", "BSDF_ANISOTROPIC"}
    )
    mix = next(node for node in nodes if node.type == "MIX_SHADER")
    assert tuple(transparent.inputs["Color"].default_value) == pytest.approx(
        (0.0, 1.0, 0.0, 1.0)
    )
    assert glossy.inputs["Roughness"].default_value == pytest.approx(0.0)
    assert mix.inputs[1].links[0].from_node == transparent
    assert mix.inputs[2].links[0].from_node == glossy
    plane.data.materials.append(material)
    projection = camera.calc_matrix_camera(
        bpy.context.evaluated_depsgraph_get(), x=100, y=100, scale_x=1.0, scale_y=1.0
    )

    assert not _world_geometry_at(camera, projection, (100, 100))(50, 50)


def test_thin_glass_generated_plane_contract_is_straight_through():
    mat = hkw.material.ThinDielectric(
        int_ior=1.5,
        ext_ior=1.0,
        color="cyan",
        specular_reflectance=0.5,
    )
    backend = BlenderBackend()
    backend._clear_scene()
    material = bpy.data.materials.new("thin glass contract")
    material.node_tree.nodes.clear()
    backend._create_thin_dielectric_material(
        material, mat, material.node_tree.nodes, material.node_tree.links
    )
    nodes = material.node_tree.nodes
    transparent = next(node for node in nodes if node.type == "BSDF_TRANSPARENT")
    glossy = next(
        node for node in nodes if node.type in {"BSDF_GLOSSY", "BSDF_ANISOTROPIC"}
    )
    fresnel = next(node for node in nodes if node.type == "FRESNEL")
    math_nodes = [node for node in nodes if node.type == "MATH"]
    twice_fresnel = next(node for node in math_nodes if node.operation == "MULTIPLY")
    one_plus_fresnel = next(node for node in math_nodes if node.operation == "ADD")
    sheet_reflectance = next(node for node in math_nodes if node.operation == "DIVIDE")
    refraction = [node for node in nodes if node.type == "BSDF_REFRACTION"]
    mix = next(node for node in nodes if node.type == "MIX_SHADER")
    face_ior = next(node for node in nodes if node.type == "MIX")
    assert not refraction
    assert tuple(transparent.inputs["Color"].default_value) == pytest.approx(
        (0.0, 1.0, 1.0, 1.0)
    )
    assert glossy.inputs["Roughness"].default_value == pytest.approx(0.0)
    assert mix.inputs["Fac"].links[0].from_node == sheet_reflectance
    assert sheet_reflectance.operation == "DIVIDE"
    assert sheet_reflectance.inputs[0].links[0].from_node == twice_fresnel
    assert sheet_reflectance.inputs[1].links[0].from_node == one_plus_fresnel
    assert twice_fresnel.inputs[0].links[0].from_node == fresnel
    assert twice_fresnel.inputs[1].default_value == pytest.approx(2.0)
    assert one_plus_fresnel.inputs[0].links[0].from_node == fresnel
    assert one_plus_fresnel.inputs[1].default_value == pytest.approx(1.0)
    assert fresnel.inputs["IOR"].links[0].from_node == face_ior
    assert face_ior.inputs["A"].default_value == pytest.approx(1.5)
    assert face_ior.inputs["B"].default_value == pytest.approx(1.0 / 1.5)


def test_thin_glass_reflection_and_transmittance_are_independent():
    mat = hkw.material.ThinDielectric(
        color="cyan", specular_reflectance=0.25, specular_transmittance=0.75
    )
    backend = BlenderBackend()
    backend._clear_scene()
    material = bpy.data.materials.new("thin glass independent")
    material.node_tree.nodes.clear()
    backend._create_thin_dielectric_material(
        material, mat, material.node_tree.nodes, material.node_tree.links
    )
    nodes = material.node_tree.nodes
    transparent = next(node for node in nodes if node.type == "BSDF_TRANSPARENT")
    glossy = next(
        node for node in nodes if node.type in {"BSDF_GLOSSY", "BSDF_ANISOTROPIC"}
    )
    mix = next(node for node in nodes if node.type == "MIX_SHADER")
    sheet_reflectance = next(
        node for node in nodes if node.type == "MATH" and node.operation == "DIVIDE"
    )
    assert tuple(transparent.inputs["Color"].default_value) == pytest.approx(
        (0.0, 0.75, 0.75, 1.0)
    )
    assert tuple(glossy.inputs["Color"].default_value) == pytest.approx(
        (0.25, 0.25, 0.25, 1.0)
    )
    assert mix.inputs["Fac"].links[0].from_node == sheet_reflectance


@pytest.mark.parametrize(
    ("color", "transmittance", "reflectance", "blocks"),
    [
        ("black", 1.0, 0.0, True),
        ("cyan", 0.0, 0.0, True),
        ("cyan", 0.75, 0.0, False),
        ("black", 1.0, 0.25, True),
    ],
)
def test_thin_glass_callout_occluder_tracks_effective_transmission(
    color, transmittance, reflectance, blocks
):
    mat = hkw.material.ThinDielectric(
        color=color,
        specular_transmittance=transmittance,
        specular_reflectance=reflectance,
    )
    backend = BlenderBackend()
    backend._clear_scene()
    material = bpy.data.materials.new("thin glass callout occluder")
    material.node_tree.nodes.clear()
    backend._create_thin_dielectric_material(
        material, mat, material.node_tree.nodes, material.node_tree.links
    )

    assert bool(material.get("_hakowan_callout_occluder")) is blocks


def test_thin_glass_transparent_bounces_are_explicit():
    backend = BlenderBackend()
    backend._clear_scene()
    scene = bpy.context.scene
    config = hkw.config()
    config.sampler.sample_count = 32
    backend._setup_render_settings(config, engine="CYCLES", environment_visible=False)
    assert scene.cycles.samples == 32
    assert scene.cycles.max_bounces == 32
    assert scene.cycles.transparent_max_bounces == 32
    assert scene.cycles.transmission_bounces == 32


@pytest.fixture
def render_glass_rgba(tmp_path, monkeypatch):
    scene = bpy.context.scene
    world = bpy.data.worlds.new("Glass test background")
    try:
        nodes = world.node_tree.nodes
        background = nodes.get("Background")
        background.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
        with monkeypatch.context() as patch:
            patch.setattr(scene, "world", world)
            patch.setattr(scene.cycles, "device", "CPU")
            patch.setattr(scene.cycles, "seed", 0)
            patch.setattr(scene.cycles, "use_denoising", False)
            patch.setattr(scene.cycles, "use_adaptive_sampling", False)

            def render(name, *, ray=None):
                strength = background.inputs["Strength"]
                if strength.is_linked:
                    world.node_tree.links.remove(strength.links[0])
                if ray is not None:
                    light_path = nodes.get("Light Path") or nodes.new(
                        "ShaderNodeLightPath"
                    )
                    world.node_tree.links.new(light_path.outputs[ray], strength)
                path = tmp_path / f"{name}.png"
                patch.setattr(scene.render, "filepath", str(path))
                bpy.ops.render.render(write_still=True)
                with PILImage.open(path) as image:
                    return np.asarray(image)

            yield render
    finally:
        bpy.data.worlds.remove(world)


@pytest.mark.parametrize("angle", [0, 45], ids=["normal", "oblique"])
def test_thin_glass_hidden_background_rgba(render_glass_rgba, angle):
    config = hkw.config()
    config.sensor = S.Orthographic(location=[0, 4 if angle else 0, 4], scale=1.8)
    config.film.width = config.film.height = 32
    config.sampler.sample_count = 128
    layer = (
        hkw.layer(_quad_with_uv())
        .mark("Surface")
        .material(
            "ThinDielectric",
            int_ior=1.5,
            ext_ior=1.0,
            specular_reflectance=0.0,
            specular_transmittance=1.0,
            color="cyan",
        )
    )
    backend = BlenderBackend()
    backend._clear_scene()
    backend._create_surface_object(next(iter(hkw.compiler.compile(layer))), 0)
    mesh = bpy.data.meshes["mesh_000"]
    backend._setup_camera(config)
    backend._setup_render_settings(config, environment_visible=False)

    bpy.ops.mesh.primitive_plane_add(size=0.25, location=(0.16, 0, -0.08))
    backing = bpy.context.object
    backing.scale.y = 2.0
    white = bpy.data.materials.new("White transmission target")
    nodes = white.node_tree.nodes
    emission = nodes.new("ShaderNodeEmission")
    emission.inputs["Color"].default_value = (1, 1, 1, 1)
    white.node_tree.links.new(
        emission.outputs["Emission"], nodes.get("Material Output").inputs["Surface"]
    )
    backing.data.materials.append(white)

    front = render_glass_rgba("front")
    mesh.flip_normals()
    back = render_glass_rgba("back")

    for side, rgba in (("front", front), ("back", back)):
        assert rgba[16, 1, 3] == 0, f"Visible background on {side}"
        red, green, blue, alpha = rgba[16, 19]
        assert alpha == 255 and red <= 4 and min(green, blue) > 220, (
            f"Expected opaque cyan over the white target on {side}: {rgba[16, 19]}"
        )
        assert int(rgba[16, 12, 3]) == pytest.approx(93, abs=12), side


def _glass_plane(backend, material):
    layer = hkw.layer(_quad_with_uv()).mark("Surface").channel(material=material)
    backend._create_surface_object(next(iter(hkw.compiler.compile(layer))), 0)
    return bpy.data.meshes["mesh_000"]


def _center_linear_rgb(rgba):
    return srgb_to_linear_array(rgba[2:6, 2:6, :3] / 255.0).mean(axis=(0, 1))


def test_smooth_glass_tints_transmission_not_reflection(render_glass_rgba):
    backend = BlenderBackend()
    backend._clear_scene()
    config = hkw.config()
    config.film.width = config.film.height = 8
    config.sampler.sample_count = 256
    config.sensor = S.Orthographic(location=(0, 0, 4), scale=0.5)
    backend._setup_camera(config)
    backend._setup_render_settings(config, environment_visible=True)
    _glass_plane(
        backend,
        hkw.material.Dielectric(
            int_ior=1.8,
            ext_ior=1.2,
            color="cyan",
            specular_reflectance=0.5,
            specular_transmittance=0.75,
        ),
    )

    reflected = render_glass_rgba("reflection", ray="Is Reflection Ray")
    transmitted = render_glass_rgba("transmission", ray="Is Transmission Ray")
    # The relative IOR is 1.5, so normal-incidence Fresnel reflectance is 4%.
    assert _center_linear_rgb(reflected) == pytest.approx([0.02] * 3, abs=0.006)
    assert _center_linear_rgb(transmitted) == pytest.approx([0, 0.72, 0.72], abs=0.02)


def _rough_glass_osl_available():
    return bpy.app.build_options.cycles_osl and not (
        sys.platform == "darwin" and "drjit" in sys.modules
    )


@pytest.mark.parametrize("distribution", ["beckmann", "ggx"])
def test_rough_glass_scales_grazing_reflection_without_changing_transmission(
    render_glass_rgba, distribution
):
    if not _rough_glass_osl_available():
        pytest.skip("Requires Cycles OSL without the macOS Dr.Jit LLVM conflict")
    config = hkw.config()
    config.film.width = config.film.height = 8
    config.sampler.sample_count = 512
    backend = BlenderBackend()
    results = []
    for reflectance in (1.0, 0.5, 0.0):
        backend._clear_scene()
        backend._setup_render_settings(config, environment_visible=True)
        _glass_plane(
            backend,
            hkw.material.RoughDielectric(
                int_ior=1.5,
                ext_ior=1.0,
                alpha=0.25,
                color="cyan",
                specular_reflectance=reflectance,
                distribution=distribution,
            ),
        )
        config.sensor = S.Orthographic(location=(4, 0, 1.3), scale=0.5)
        backend._setup_camera(config)
        reflected = render_glass_rgba(f"reflect-{reflectance}", ray="Is Reflection Ray")
        config.sensor.location = [4, 0, -4]
        backend._setup_camera(config)
        transmitted = render_glass_rgba(
            f"transmit-{reflectance}", ray="Is Transmission Ray"
        )
        results.append(
            (_center_linear_rgb(reflected)[0], _center_linear_rgb(transmitted)[1])
        )

    (full_red, full_green), (half_red, half_green), (zero_red, zero_green) = results
    assert full_red > 0.014
    assert half_red / full_red == pytest.approx(0.5, rel=0.15)
    assert zero_red < 0.001
    assert full_green > 0.005
    assert (half_green, zero_green) == pytest.approx((full_green, full_green), rel=0.12)


def test_rough_glass_osl_is_scoped_to_the_cycles_render(tmp_path, monkeypatch):
    scene = bpy.context.scene
    monkeypatch.setattr(scene.render, "engine", "BLENDER_EEVEE")
    monkeypatch.setattr(scene.cycles, "device", "CPU")
    monkeypatch.setattr(scene.cycles, "shading_system", False)

    config = hkw.config()
    config.film.width = config.film.height = 8
    config.sampler.sample_count = 1
    config.sensor = S.Orthographic(location=(0, 0, 4), scale=0.5)
    plane = hkw.layer(_quad_with_uv()).mark("Surface")
    rough = plane.channel(material=hkw.material.RoughDielectric())
    hkw.render(rough, config, filename=tmp_path / "glass.png", backend="blender")
    assert scene.cycles.shading_system == _rough_glass_osl_available()

    matte = plane.channel(material=hkw.material.Diffuse("red"))
    hkw.render(matte, config, filename=tmp_path / "matte.png", backend="blender")
    assert not scene.cycles.shading_system


@pytest.mark.parametrize("strength", [0.0, 0.75], ids=["blocked", "tinted"])
@pytest.mark.parametrize("device", ["CPU", "GPU"], ids=["cpu", "gpu-fallback"])
def test_rough_glass_transmits_above_smooth_critical_angle(
    render_glass_rgba, monkeypatch, strength, device
):
    backend = BlenderBackend()
    backend._clear_scene()
    config = hkw.config()
    config.film.width = config.film.height = 8
    config.sampler.sample_count = 128
    backend._setup_render_settings(config, environment_visible=True)
    with monkeypatch.context() as patch:
        # Select the GPU shader fallback without requiring GPU hardware to render it.
        patch.setattr(bpy.context.scene.cycles, "device", device)
        _glass_plane(
            backend,
            hkw.material.RoughDielectric(
                int_ior=1.5,
                ext_ior=1.0,
                alpha=0.25,
                color="cyan",
                specular_transmittance=strength,
            ),
        )
    assert bpy.context.scene.cycles.shading_system == (
        device == "CPU" and _rough_glass_osl_available()
    )

    # Look at the glass-to-air side. At 45 degrees a smooth interface totally
    # reflects, but some tilted microfacets in the rough material still transmit.
    for x in (0, 4):
        config.sensor = S.Orthographic(location=(x, 0, -4), scale=0.5)
        backend._setup_camera(config)
        rgba = render_glass_rgba(f"rough-{x}", ray="Is Transmission Ray")
        red, green, blue = _center_linear_rgb(rgba)
        assert red < 0.005
        if strength == 0:
            assert max(green, blue) < 0.005
        else:
            assert min(green, blue) > 0.015


@pytest.mark.parametrize(
    "glass_type", [hkw.material.Dielectric, hkw.material.RoughDielectric]
)
@pytest.mark.parametrize(
    "glass_on_back", [False, True], ids=["glass-front", "glass-back"]
)
def test_solid_glass_and_diffuse_render_on_requested_faces(
    render_glass_rgba, glass_type, glass_on_back
):
    backend = BlenderBackend()
    backend._clear_scene()
    config = hkw.config()
    config.film.width = config.film.height = 8
    config.sampler.sample_count = 64
    config.sensor = S.Orthographic(location=(0, 0, 4), scale=0.5)
    backend._setup_camera(config)
    backend._setup_render_settings(config, environment_visible=True)

    glass = glass_type(int_ior=1.5, ext_ior=1.0, color="blue")
    diffuse = hkw.material.Diffuse("red")
    front, back = (diffuse, glass) if glass_on_back else (glass, diffuse)
    front.back_side = back
    mesh = _glass_plane(backend, front)
    front_rgb = _center_linear_rgb(render_glass_rgba("front"))
    mesh.flip_normals()
    back_rgb = _center_linear_rgb(render_glass_rgba("back"))

    glass_rgb, diffuse_rgb = (
        (back_rgb, front_rgb) if glass_on_back else (front_rgb, back_rgb)
    )
    assert glass_rgb[2] > glass_rgb[0] + 0.4, glass_rgb
    assert diffuse_rgb[0] > diffuse_rgb[2] + 0.4, diffuse_rgb


def test_thin_glass_back_side_still_transmits(render_glass_rgba):
    backend = BlenderBackend()
    backend._clear_scene()
    config = hkw.config()
    config.film.width = config.film.height = 8
    config.sampler.sample_count = 64
    config.sensor = S.Orthographic(location=(0, 0, -4), scale=0.5)
    backend._setup_camera(config)
    backend._setup_render_settings(config, environment_visible=True)
    _glass_plane(
        backend,
        hkw.material.Diffuse("red", back_side=hkw.material.ThinDielectric()),
    )

    rgba = render_glass_rgba("thin-back", ray="Is Transmission Ray")
    assert _center_linear_rgb(rgba).min() > 0.8


@pytest.mark.parametrize(
    "glass_type", [hkw.material.Dielectric, hkw.material.RoughDielectric]
)
def test_solid_glass_absorption_uses_ray_length_and_front_medium(
    render_glass_rgba, glass_type
):
    medium = hkw.material.Medium
    rgb_medium = medium(albedo="black", sigma_t=(2.0, 1.0, 0.0), scale=2.0)
    # Every slab has an absorbing glass back_side. Even the clear reference must
    # ignore that medium: exiting through a different shader cannot change the interior.
    back = hkw.material.Dielectric(
        int_ior=1.0, ext_ior=1.0, medium=medium(albedo=0, sigma_t=10.0)
    )
    slabs = [
        # Label, thickness, lateral size, front medium, expected extinction per unit.
        ("clear reference", 0.25, 0.75, None, (0, 0, 0)),
        ("RGB", 0.25, 0.75, rgb_medium, (4, 2, 0)),
        ("larger bounds", 0.25, 1.5, rgb_medium, (4, 2, 0)),
        ("longer path", 0.75, 0.75, rgb_medium, (4, 2, 0)),
        ("default extinction", 0.75, 0.75, medium(albedo=0), (1, 1, 1)),
        ("scalar extinction", 0.25, 0.75, medium(albedo=0, sigma_t=2), (2, 2, 2)),
        ("zero extinction", 0.75, 0.75, medium(albedo=0, sigma_t=0), (0, 0, 0)),
        ("unsupported scattering", 0.75, 0.75, medium(albedo=0.5), (0, 0, 0)),
    ]
    backend = BlenderBackend()
    backend._clear_scene()
    config = hkw.config()
    config.film.width, config.film.height = 8 * len(slabs), 8
    config.sampler.sample_count = 64
    config.sensor = S.Orthographic(location=(0, 0, 4), scale=len(slabs))
    backend._setup_camera(config)
    backend._setup_render_settings(config, environment_visible=True)
    plane = hkw.layer(_quad_with_uv()).mark("Surface")
    for i, (_, thickness, lateral_size, front_medium, _) in enumerate(slabs):
        glass = glass_type(
            int_ior=1.0, ext_ior=1.0, medium=front_medium, back_side=back
        )
        if isinstance(glass, hkw.material.RoughDielectric):
            glass.alpha = (
                0.0  # Keep ray length fixed while exercising the rough material path.
            )
        view = next(iter(hkw.compiler.compile(plane.channel(material=glass))))
        bpy.ops.mesh.primitive_cube_add(
            size=1, location=(i - (len(slabs) - 1) / 2, 0, 0)
        )
        obj = bpy.context.object
        obj.scale = (0.75, lateral_size, thickness)
        obj.data.materials.append(backend._create_material(view, i))

    rgba = render_glass_rgba("slabs")
    for i, (label, thickness, _, _, extinction) in enumerate(slabs):
        rgb = _center_linear_rgb(rgba[:, 8 * i : 8 * (i + 1)])
        expected = np.exp(-thickness * np.array(extinction))
        assert rgb == pytest.approx(expected, abs=0.025), label


# --------------------------------------------------------------------------- #
# Image / normal / bump textures                                              #
# --------------------------------------------------------------------------- #


def _quad_with_uv() -> lagrange.SurfaceMesh:
    mesh = lagrange.SurfaceMesh()
    mesh.add_vertices(
        np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=np.float64)
    )
    mesh.add_triangles(np.array([[0, 1, 2], [0, 2, 3]], dtype=np.uint32))
    mesh.create_attribute(
        "uv",
        element=lagrange.AttributeElement.Vertex,
        usage=lagrange.AttributeUsage.UV,
        initial_values=np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float64),
    )
    return mesh


def _write_png(mode="RGB", color=(200, 100, 50)) -> str:
    path = tempfile.mktemp(suffix=".png")
    PILImage.new(mode, (8, 8), color).save(path)
    return path


def _build_material(layer):
    view = list(hkw.compiler.compile(layer))[0]
    backend = BlenderBackend()
    backend._clear_scene()
    backend._create_surface_object(view, 0)
    mesh = bpy.data.meshes["mesh_000"]
    nodes = bpy.data.materials["material_000"].node_tree.nodes
    bsdf = next(n for n in nodes if n.type == "BSDF_PRINCIPLED")
    return mesh, nodes, bsdf


def _source_type(socket):
    return socket.links[0].from_node.type if socket.links else None


class TestImageTexture:
    def test_image_base_color_wired(self):
        png = _write_png()
        mesh, nodes, bsdf = _build_material(
            hkw.layer()
            .data(_quad_with_uv())
            .mark(hkw.mark.Surface)
            .channel(
                material=hkw.material.Diffuse(
                    reflectance=hkw.texture.Image(filename=png)
                )
            )
        )
        assert any(n.type == "TEX_IMAGE" for n in nodes)
        assert _source_type(bsdf.inputs["Base Color"]) == "TEX_IMAGE"
        assert "UVMap" in mesh.uv_layers.keys()


class TestHybridSurface:
    def test_surface_export_accepts_hybrid_facets(self):
        mesh = lagrange.SurfaceMesh()
        mesh.add_vertices(
            np.array(
                [
                    [0.0, 0.0, 0.0],
                    [1.0, 0.0, 0.0],
                    [1.0, 1.0, 0.0],
                    [2.0, 0.0, 0.0],
                    [3.0, 0.0, 0.0],
                    [3.0, 1.0, 0.0],
                    [2.0, 1.0, 0.0],
                ]
            )
        )
        mesh.add_triangle(0, 1, 2)
        mesh.add_polygon(np.array([3, 4, 5, 6], dtype=np.uint32))
        view = hkw.compiler.compile(hkw.layer(mesh))[0]

        backend = BlenderBackend()
        backend._clear_scene()
        backend._create_view_object(view, 0)

        blender_mesh = bpy.data.meshes["mesh_000"]
        assert [len(poly.vertices) for poly in blender_mesh.polygons] == [3, 4]
        assert [mesh.get_facet_size(i) for i in range(mesh.num_facets)] == [3, 4]


class TestFur:
    def _fur_view(self, n=8, segments=5):
        mesh = lagrange.SurfaceMesh()
        mesh.add_vertex([0.0, 0.0, 0.0])
        mesh.add_vertex([1.0, 0.0, 0.0])
        mesh.add_vertex([1.0, 1.0, 0.0])
        mesh.add_vertex([0.0, 1.0, 0.0])
        mesh.add_triangle(0, 1, 2)
        mesh.add_triangle(0, 2, 3)
        mesh.create_attribute(
            "flow",
            element=lagrange.AttributeElement.Facet,
            usage=lagrange.AttributeUsage.Vector,
            initial_values=np.array(
                [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float64
            ),
        )
        layer = (
            hkw.layer(mesh)
            .transform(
                hkw.transform.Fur(vec_field="flow", n=n, segments=segments, seed=1)
            )
            .mark("curve")
            .material("Hair")
        )
        return list(hkw.compiler.compile(layer))[0]

    def test_fur_creates_native_hair_curves(self):
        n, segments = 8, 5
        view = self._fur_view(n=n, segments=segments)
        backend = BlenderBackend()
        backend._clear_scene()
        backend._create_view_object(view, 0)

        # Fur is rendered as a native hair-Curves datablock (Cycles hair
        # primitives), not a beveled mesh-tube CURVE.
        assert "fur_000" in bpy.data.hair_curves
        curves = bpy.data.hair_curves["fur_000"]
        assert len(curves.curves) == n
        assert len(curves.points) == n * (segments + 1)
        assert curves.attributes.get("radius") is not None

        # The Hair BSDF material is assigned to the object.
        obj = bpy.data.objects["fur_000"]
        assert len(obj.data.materials) == 1
        mat_nodes = obj.data.materials[0].node_tree.nodes
        assert any(node.type == "BSDF_HAIR_PRINCIPLED" for node in mat_nodes)

    def test_fur_children_geometry_nodes_expand_strands(self):
        n, segments, children = 6, 5, 8
        mesh = lagrange.SurfaceMesh()
        for v in ([0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]):
            mesh.add_vertex([float(c) for c in v])
        mesh.add_triangle(0, 1, 2)
        mesh.add_triangle(0, 2, 3)
        mesh.create_attribute(
            "flow",
            element=lagrange.AttributeElement.Facet,
            usage=lagrange.AttributeUsage.Vector,
            initial_values=np.array(
                [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float64
            ),
        )
        layer = (
            hkw.layer(mesh)
            .transform(
                hkw.transform.Fur(
                    vec_field="flow",
                    n=n,
                    segments=segments,
                    children=children,
                    clump=0.6,
                    seed=1,
                )
            )
            .mark("curve")
            .material("Hair")
        )
        view = list(hkw.compiler.compile(layer))[0]
        backend = BlenderBackend()
        backend._clear_scene()
        backend._create_view_object(view, 0)

        obj = bpy.data.objects["fur_000"]
        # A Geometry Nodes modifier is attached ...
        assert any(m.type == "NODES" for m in obj.modifiers)
        # ... the base data still holds only the guide strands ...
        assert len(bpy.data.hair_curves["fur_000"].curves) == n
        # ... but the evaluated geometry expands to n * children hairs.
        depsgraph = bpy.context.evaluated_depsgraph_get()
        evaluated = obj.evaluated_get(depsgraph)
        assert len(evaluated.data.curves) == n * children

    def _fur_hair_nodes(self, **mat_kwargs):
        mesh = lagrange.SurfaceMesh()
        for v in ([0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]):
            mesh.add_vertex([float(c) for c in v])
        mesh.add_triangle(0, 1, 2)
        mesh.add_triangle(0, 2, 3)
        mesh.create_attribute(
            "flow",
            element=lagrange.AttributeElement.Facet,
            usage=lagrange.AttributeUsage.Vector,
            initial_values=np.array(
                [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float64
            ),
        )
        mesh.create_attribute(
            "s",
            element=lagrange.AttributeElement.Facet,
            usage=lagrange.AttributeUsage.Scalar,
            initial_values=np.array([0.2, 0.8], dtype=np.float64),
        )
        layer = (
            hkw.layer(mesh)
            .transform(hkw.transform.Fur(vec_field="flow", n=6, seed=1))
            .mark("curve")
            .material("Hair", **mat_kwargs)
        )
        view = list(hkw.compiler.compile(layer))[0]
        backend = BlenderBackend()
        backend._clear_scene()
        backend._create_view_object(view, 0)
        return bpy.data.objects["fur_000"].data.materials[0].node_tree.nodes

    def _hair_bsdf(self, nodes):
        return next(n for n in nodes if n.type == "BSDF_HAIR_PRINCIPLED")

    def test_fur_hair_constant_rgb_color(self):
        # A constant RGB color uses the COLOR parametrization with the (linear)
        # color; blue channel dominates for a blue input.
        bsdf = self._hair_bsdf(self._fur_hair_nodes(color=[0.15, 0.35, 0.95]))
        assert bsdf.parametrization == "COLOR"
        rgba = list(bsdf.inputs["Color"].default_value)
        assert rgba[2] > rgba[0]  # blue > red

    def test_fur_hair_data_color_falls_back_to_melanin(self):
        # A data-driven color isn't supported by the hair renderer -> melanin.
        bsdf = self._hair_bsdf(
            self._fur_hair_nodes(
                color=hkw.texture.ScalarField(data="s", colormap="viridis")
            )
        )
        assert bsdf.parametrization == "MELANIN"

    def test_fur_hair_root_tip_gradient(self):
        # A root/tip gradient builds a Hair Info -> ColorRamp -> Color graph.
        nodes = self._fur_hair_nodes(
            root_color=[0.05, 0.02, 0.01], tip_color=[0.9, 0.65, 0.3]
        )
        bsdf = self._hair_bsdf(nodes)
        assert bsdf.parametrization == "COLOR"
        assert bsdf.inputs["Color"].is_linked
        assert any(n.type == "HAIR_INFO" for n in nodes)
        ramp = next(n for n in nodes if n.type == "VALTORGB")
        # Ramp endpoints hold the (linear) root and tip colors: dark -> light.
        root_v = sum(ramp.color_ramp.elements[0].color[:3])
        tip_v = sum(ramp.color_ramp.elements[1].color[:3])
        assert tip_v > root_v

    def test_fur_hair_color_variation_adds_huesaturation(self):
        # Per-strand variation on a constant color inserts a Hue/Sat/Value node
        # driven by the Hair Info random output.
        nodes = self._fur_hair_nodes(color=[0.4, 0.25, 0.13], color_variation=0.5)
        assert any(n.type == "HUE_SAT" for n in nodes)
        assert any(n.type == "HAIR_INFO" for n in nodes)

    def test_fur_hair_melanin_variation_sets_random_color(self):
        # Variation with the melanin parametrization uses the BSDF Random Color.
        bsdf = self._hair_bsdf(self._fur_hair_nodes(color_variation=0.3))
        assert bsdf.parametrization == "MELANIN"
        assert bsdf.inputs["Random Color"].default_value == pytest.approx(0.3)


class TestSmoke:
    @pytest.mark.skipif(
        os.environ.get("CI") == "true",
        reason="headless Blender render not supported in CI",
    )
    def test_blender_render_produces_image(self, triangle, tmp_path):
        """End-to-end smoke: exercises the full bpy render path (EEVEE, 16×16)."""
        config = hkw.config()
        config.film.width = 16
        config.film.height = 16
        config.sampler.sample_count = 1
        layer = hkw.layer().data(triangle).mark(hkw.mark.Surface)
        out = tmp_path / "smoke.png"
        result = hkw.render(
            layer,
            config,
            filename=out,
            backend="blender",
            blender_engine="BLENDER_EEVEE",
        )
        assert out.exists() and out.stat().st_size > 0
        assert result.image is not None
        assert result.image.size == (16, 16)
        assert result.path == out

        # Rendering without filename returns in-memory image and None path
        result_no_file = hkw.render(
            layer,
            config,
            backend="blender",
            blender_engine="BLENDER_EEVEE",
        )
        assert result_no_file.path is None
        assert result_no_file.image is not None
        assert result_no_file.image.size == (16, 16)

    @pytest.mark.skipif(
        os.environ.get("CI") == "true",
        reason="headless Blender render not supported in CI",
    )
    def test_blender_composites_semantic_overlays(self, triangle, tmp_path):
        config = hkw.config()
        config.film.width = 64
        config.film.height = 160
        config.sampler.sample_count = 1
        layer = (
            hkw.layer(triangle)
            .material(
                "Diffuse",
                hkw.texture.ScalarField(
                    hkw.attribute("vertex_data", unit="m"),
                    legend=hkw.Legend(title="Distance", width=120),
                ),
            )
            .annotate("Blender", background="black")
        )
        output = tmp_path / "overlay.png"

        hkw.render(
            layer,
            config,
            filename=output,
            backend="blender",
            blender_engine="BLENDER_EEVEE",
        )

        with PILImage.open(output) as image:
            assert image.size == (184, 160)

    def _smoke_layer(self, triangle):
        config = hkw.config()
        config.film.width = config.film.height = 16
        config.sampler.sample_count = 1
        return hkw.layer().data(triangle).mark(hkw.mark.Surface), config

    @pytest.mark.skipif(
        os.environ.get("CI") == "true",
        reason="headless Blender render not supported in CI",
    )
    @pytest.mark.parametrize("ext", [".png", ".webp", ".jpg", ".tif"])
    def test_blender_writes_pillow_formats(self, triangle, tmp_path, ext):
        """Non-EXR LDR output is re-encoded from PNG via Pillow, so any
        Pillow-writable format is produced and no PNG intermediate is left."""
        layer, config = self._smoke_layer(triangle)
        out = tmp_path / f"img{ext}"
        result = hkw.render(
            layer,
            config,
            filename=out,
            backend="blender",
            blender_engine="BLENDER_EEVEE",
        )
        assert result.path == out
        assert out.exists() and out.stat().st_size > 0
        with PILImage.open(out) as im:
            assert im.size == (16, 16)
        # The PNG intermediate must not leak into the output directory.
        if ext != ".png":
            assert not (tmp_path / "img.png").exists()

    @pytest.mark.skipif(
        os.environ.get("CI") == "true",
        reason="headless Blender render not supported in CI",
    )
    def test_blender_webp_does_not_clobber_existing_png(self, triangle, tmp_path):
        """Rendering ``scene.webp`` must not touch a pre-existing ``scene.png``."""
        sentinel = tmp_path / "scene.png"
        sentinel.write_bytes(b"SENTINEL")
        layer, config = self._smoke_layer(triangle)
        hkw.render(
            layer,
            config,
            filename=tmp_path / "scene.webp",
            backend="blender",
            blender_engine="BLENDER_EEVEE",
        )
        assert (tmp_path / "scene.webp").exists()
        assert sentinel.read_bytes() == b"SENTINEL"

    @pytest.mark.skipif(
        os.environ.get("CI") == "true",
        reason="headless Blender render not supported in CI",
    )
    def test_blender_unsupported_format_raises(self, triangle, tmp_path):
        layer, config = self._smoke_layer(triangle)
        with pytest.raises(ValueError, match="Unsupported output image format"):
            hkw.render(
                layer,
                config,
                filename=tmp_path / "img.xyz",
                backend="blender",
                blender_engine="BLENDER_EEVEE",
            )

    @pytest.mark.skipif(
        os.environ.get("CI") == "true",
        reason="headless Blender render not supported in CI",
    )
    @pytest.mark.parametrize(
        "with_depth", [False, True], ids=["facet-only", "with-depth"]
    )
    def test_blender_facet_id_stays_lossless_for_lossy_output(
        self, triangle, tmp_path, with_depth
    ):
        """A lossy main format (.jpg) must not corrupt the discrete facet-id
        sidecar: it stays PNG (FACET_ID.discrete lossless contract), not .jpg."""
        layer, config = self._smoke_layer(triangle)
        config.facet_id = True
        config.depth = with_depth
        out = tmp_path / "img.jpg"
        hkw.render(
            layer,
            config,
            filename=out,
            backend="blender",
            blender_engine="BLENDER_EEVEE",
        )
        assert out.exists()
        # Sidecar is kept lossless as PNG; the lossy .jpg sidecar must not exist.
        assert (tmp_path / "img_facet_id.png").exists()
        assert not (tmp_path / "img_facet_id.jpg").exists()
        assert (tmp_path / "img_depth.jpg").exists() == with_depth

    @pytest.mark.skipif(
        os.environ.get("CI") == "true",
        reason="headless Blender render not supported in CI",
    )
    def test_blender_facet_id_does_not_rerun_depth_compositor(self, triangle, tmp_path):
        layer, config = self._smoke_layer(triangle)
        config.depth = config.facet_id = True
        hkw.render(
            layer,
            config,
            filename=tmp_path / "img.png",
            backend="blender",
            blender_engine="BLENDER_EEVEE",
        )

        assert (tmp_path / "img_depth.png").is_file()
        assert (tmp_path / "img_facet_id.png").is_file()
        # The beauty render consumes this intermediate. A second compositor run
        # would recreate it in the output directory for a native PNG render.
        assert not (tmp_path / "img_depth_raw.exr").exists()


class TestNormalAndBumpMap:
    def test_normal_map_wired(self):
        nrm = _write_png(color=(128, 128, 255))
        _, nodes, bsdf = _build_material(
            hkw.layer()
            .data(_quad_with_uv())
            .mark(hkw.mark.Surface)
            .channel(
                material=hkw.material.Diffuse(reflectance="ivory"),
                normal_map=hkw.channel.NormalMap(
                    texture=hkw.texture.Image(filename=nrm, raw=True)
                ),
            )
        )
        assert any(n.type == "NORMAL_MAP" for n in nodes)
        assert _source_type(bsdf.inputs["Normal"]) == "NORMAL_MAP"

    def test_bump_map_wired(self):
        bmp = _write_png(mode="L", color=128)
        _, nodes, bsdf = _build_material(
            hkw.layer()
            .data(_quad_with_uv())
            .mark(hkw.mark.Surface)
            .channel(
                material=hkw.material.Diffuse(reflectance="ivory"),
                bump_map=hkw.channel.BumpMap(
                    texture=hkw.texture.Image(filename=bmp, raw=True), scale=0.5
                ),
            )
        )
        bump = next(n for n in nodes if n.type == "BUMP")
        assert _source_type(bsdf.inputs["Normal"]) == "BUMP"
        assert bump.inputs["Distance"].default_value == pytest.approx(0.5)

    def test_normal_and_bump_compose(self):
        nrm = _write_png(color=(128, 128, 255))
        bmp = _write_png(mode="L", color=128)
        _, nodes, bsdf = _build_material(
            hkw.layer()
            .data(_quad_with_uv())
            .mark(hkw.mark.Surface)
            .channel(
                material=hkw.material.Diffuse(reflectance="ivory"),
                normal_map=hkw.channel.NormalMap(
                    texture=hkw.texture.Image(filename=nrm, raw=True)
                ),
                bump_map=hkw.channel.BumpMap(
                    texture=hkw.texture.Image(filename=bmp, raw=True)
                ),
            )
        )
        bump = next(n for n in nodes if n.type == "BUMP")
        # Bump drives the BSDF normal; the normal map feeds the bump node.
        assert _source_type(bsdf.inputs["Normal"]) == "BUMP"
        assert _source_type(bump.inputs["Normal"]) == "NORMAL_MAP"


class TestBackSide:
    def test_back_side_builds_mix_shader(self):
        _, nodes, _ = _build_material(
            hkw.layer()
            .data(_quad_with_uv())
            .mark(hkw.mark.Surface)
            .channel(
                material=hkw.material.Diffuse(
                    "red",
                    back_side=hkw.material.Principled(color="blue", metallic=1.0),
                )
            )
        )
        # A back_side mixes a second BSDF in via the Geometry "Backfacing" output.
        assert any(n.type == "MIX_SHADER" for n in nodes)
        assert any(n.type == "NEW_GEOMETRY" for n in nodes)
        assert sum(1 for n in nodes if n.type == "BSDF_PRINCIPLED") == 2
        assert bpy.data.materials["material_000"].use_backface_culling is False

    def test_back_side_textured_back_falls_back(self):
        mesh = _quad_with_uv()
        mesh.create_attribute(
            "scalar",
            element=lagrange.AttributeElement.Vertex,
            usage=lagrange.AttributeUsage.Scalar,
            initial_values=np.array([0.0, 0.3, 0.6, 1.0], dtype=np.float64),
        )
        _, nodes, _ = _build_material(
            hkw.layer()
            .data(mesh)
            .mark(hkw.mark.Surface)
            .channel(
                material=hkw.material.Diffuse(
                    "red",
                    back_side=hkw.material.Diffuse(
                        reflectance=hkw.texture.ScalarField(
                            data=hkw.attribute(name="scalar")
                        )
                    ),
                )
            )
        )
        # The textured back color is unsupported; it falls back to a flat BSDF
        # but the mix structure is still built.
        assert any(n.type == "MIX_SHADER" for n in nodes)
        assert sum(1 for n in nodes if n.type == "BSDF_PRINCIPLED") == 2


def test_blender_directional_light_and_environment_visibility():
    from hakowan.setup.emitter import Directional

    backend = BlenderBackend()
    backend._clear_scene()
    config = hkw.config()
    config.emitters = [Directional(direction=[0, 0, -1], color="red", intensity=2.5)]

    backend._setup_lighting(config)
    lights = [obj.data for obj in bpy.context.scene.objects if obj.type == "LIGHT"]
    assert len(lights) == 1
    assert lights[0].type == "SUN"
    assert lights[0].energy == pytest.approx(2.5)
    assert tuple(lights[0].color) == pytest.approx((1.0, 0.0, 0.0))

    backend._setup_render_settings(
        config, engine="BLENDER_EEVEE", environment_visible=True
    )
    assert not bpy.context.scene.render.film_transparent


@pytest.mark.skipif(
    os.environ.get("CI") == "true",
    reason="headless Blender render not supported in CI",
)
def test_blender_opaque_callout_jpeg_avoids_rendered_geometry(tmp_path, monkeypatch):
    mesh = lagrange.SurfaceMesh()
    mesh.add_vertices(np.array([[-0.5, -0.5, 0.0], [0.5, -0.5, 0.0], [0, 0.5, 0.0]]))
    mesh.add_triangle(0, 1, 2)
    layer = hkw.layer(mesh).mark("Surface").material("Diffuse", "red")
    config = hkw.config()
    config.film.width, config.film.height = 128, 96
    config.sensor = S.Orthographic(
        scale=2.0, location=(0, 0, 5), target=(0, 0, 0), up=(0, 1, 0)
    )
    config.sampler.sample_count = 1
    config.environment_visible = True
    monkeypatch.setattr(bpy.context.scene.render, "pixel_aspect_x", 1.5)
    monkeypatch.setattr(bpy.context.scene.render, "pixel_aspect_y", 1.0)
    backend_options = {"backend": "blender", "blender_engine": "BLENDER_EEVEE"}

    base_path = tmp_path / "base.jpg"
    hkw.render(layer, config, filename=base_path, **backend_options)
    callout_path = tmp_path / "callout.jpg"
    hkw.render(
        layer.annotate(
            hkw.WorldAnnotation(
                "point",
                (0, 0, 0),
                color="white",
                background="magenta",
                arrow=False,
                font_size=12,
            )
        ),
        config,
        filename=callout_path,
        **backend_options,
    )

    with (
        PILImage.open(base_path) as base_image,
        PILImage.open(callout_path) as callout_image,
    ):
        base = np.asarray(base_image.convert("RGB"), dtype=np.int16)
        callout = np.asarray(callout_image.convert("RGB"), dtype=np.int16)
    background = base[0, 0]
    geometry = np.any(np.abs(base - background) > 30, axis=2)
    magenta = (
        (callout[:, :, 0] > 120) & (callout[:, :, 1] < 140) & (callout[:, :, 2] > 120)
    )

    assert magenta.any()
    assert not np.any(magenta & geometry)
