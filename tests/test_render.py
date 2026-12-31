import os
import sys
import logging

import pytest
import pathlib
import lagrange
import numpy as np
import hakowan as hkw

if sys.platform == "win32" and os.environ.get("CI") == "true":
    pytest.skip(
        "mitsuba/Dr.Jit causes process crash on Windows CI during Python shutdown",
        allow_module_level=True,
    )

mi = pytest.importorskip("mitsuba", reason="mitsuba not installed")

from hakowan.backends.mitsuba.render import (
    _write_yaml_atomically,
    generate_base_config,
    generate_scene_config,
)


def test_mitsuba_yaml_save_keeps_existing_file_on_partial_write(monkeypatch, tmp_path):
    import hakowan.backends.mitsuba.render as mitsuba_render

    destination = tmp_path / "scene.yaml"
    destination.write_text("previous scene")

    def fail_after_partial_write(value, stream, **kwargs):
        stream.write("partial scene")
        raise OSError("simulated serialization failure")

    monkeypatch.setattr(mitsuba_render.yaml, "dump", fail_after_partial_write)
    with pytest.raises(OSError, match="simulated serialization failure"):
        _write_yaml_atomically(destination, {"scene": "new"})

    assert destination.read_text() == "previous scene"
    assert list(tmp_path.iterdir()) == [destination]


def _box_mesh():
    mesh = lagrange.SurfaceMesh()
    mesh.add_vertices(
        np.array(
            [
                [-0.5, -0.5, -0.5],
                [0.5, -0.5, -0.5],
                [0.5, 0.5, -0.5],
                [-0.5, 0.5, -0.5],
                [-0.5, -0.5, 0.5],
                [0.5, -0.5, 0.5],
                [0.5, 0.5, 0.5],
                [-0.5, 0.5, 0.5],
            ]
        )
    )
    mesh.add_triangles(
        np.array(
            [
                [4, 5, 6],
                [4, 6, 7],
                [0, 2, 1],
                [0, 3, 2],
                [0, 4, 7],
                [0, 7, 3],
                [1, 2, 6],
                [1, 6, 5],
                [3, 7, 6],
                [3, 6, 2],
                [0, 1, 5],
                [0, 5, 4],
            ],
            dtype=np.uint32,
        )
    )
    return mesh


def _curve_layer(values, *, categories):
    mesh = lagrange.SurfaceMesh()
    mesh.add_vertices(
        np.array(
            [
                [-0.5, 0.0, 0.0],
                [0.5, 0.0, 0.0],
                [-0.5, 0.0, 0.4],
                [0.5, 0.0, 0.4],
            ],
            dtype=np.float64,
        )
    )
    mesh.add_polygons(np.array([[0, 1], [2, 3]], dtype=np.uint32))
    mesh.create_attribute(
        "path_id",
        element=lagrange.AttributeElement.Vertex,
        usage=lagrange.AttributeUsage.Scalar,
        initial_values=np.asarray(values, dtype=np.float64),
    )
    return (
        hkw.layer(mesh)
        .mark(hkw.mark.Curve)
        .channel(
            material=hkw.material.Principled(
                color=hkw.texture.ScalarField(
                    "path_id", categories=categories, legend=False
                )
            ),
            size=0.02,
        )
    )


def _facet_curve_layer(values, *, categories):
    mesh = lagrange.SurfaceMesh()
    mesh.add_vertices(
        np.array(
            [[-0.5, 0.0, 0.0], [0.0, 0.0, 0.0], [0.5, 0.0, 0.0]],
            dtype=np.float64,
        )
    )
    mesh.add_polygons(np.array([[0, 1], [1, 2]], dtype=np.uint32))
    mesh.create_attribute(
        "path_id",
        element=lagrange.AttributeElement.Facet,
        usage=lagrange.AttributeUsage.Scalar,
        initial_values=np.asarray(values, dtype=np.float64),
    )
    return (
        hkw.layer(mesh)
        .mark(hkw.mark.Curve)
        .channel(
            material=hkw.material.Principled(
                color=hkw.texture.ScalarField(
                    "path_id", categories=categories, legend=False
                )
            ),
            size=0.02,
        )
    )


class TestRender:
    def test_render(self, triangle):
        mesh = triangle
        base = hkw.layer().data(mesh).mark(hkw.mark.Surface)

        scene = hkw.compiler.compile(base)
        scene_config = generate_scene_config(scene)
        assert len(scene_config) == 1

        for shape_id, shape in scene_config.items():
            assert shape["type"] == "ply"
            assert pathlib.Path(shape["filename"]).exists()

    def test_mitsuba_render_produces_image(self, triangle, tmp_path):
        """End-to-end smoke test that actually invokes ``mi.render``.

        This exercises Dr.Jit's render path (which dlopens libLLVM even for the
        scalar variant in Mitsuba 3.8); the config-only tests above never call
        ``mi.render`` and so would not catch a broken LLVM backend.
        """
        config = hkw.config()
        config.film.width = 16
        config.film.height = 16
        base = hkw.layer().data(triangle).mark(hkw.mark.Surface)
        out = tmp_path / "smoke.png"
        result = hkw.render(base, config, filename=out, backend="mitsuba")
        assert result.image is not None
        assert tuple(result.image.shape[:2]) == (16, 16)
        assert result.path == out
        assert out.exists() and out.stat().st_size > 0

    @pytest.mark.parametrize(
        ("color", "expected", "atol"),
        [
            ("white", (1, 1, 1), 0.01),
            (0.0, (0, 0, 0), 0.01),
            ("#8040ff", (0.216, 0.051, 1), 0.01),
            ("#ff1515", (1.0, 0.0075, 0.0075), 0.002),
        ],
    )
    def test_mitsuba_color_environment_behind_thin_glass(
        self, two_triangles, color, expected, atol, tmp_path
    ):
        from PIL import Image

        layer = hkw.layer(two_triangles).channel(
            material=hkw.material.ThinDielectric(
                color="blue", int_ior=1.5, ext_ior=1.0, specular_reflectance=0.0
            )
        )
        figure = (
            hkw.figure(layer)
            .environment(preset=color, visible=True)
            .output(width=32, height=32, sampler_seed=17)
        )
        path = tmp_path / "color-environment.png"
        result = hkw.render(figure, filename=path, backend="mitsuba")
        pixels = np.asarray(result.image)
        np.testing.assert_allclose(pixels[2, 2, :3], expected, atol=atol)
        # The sheet transmits only blue, with a small Fresnel loss.
        np.testing.assert_allclose(
            pixels[13:19, 13:19, :3].mean(axis=(0, 1)),
            (0, 0, expected[2] * 12 / 13),
            atol=0.03,
        )
        if color == "white":
            with Image.open(path) as image:
                assert image.getpixel((2, 2))[:3] == (255, 255, 255)

    def test_mitsuba_dielectric_reflection_and_transmission_render_independently(
        self, two_triangles, tmp_path
    ):
        from PIL import Image

        from hakowan.setup.emitter import Envmap
        from hakowan.setup.sensor import Perspective

        layer = (
            hkw.layer(two_triangles)
            .scale(2.0)
            .translate((-1.0, -1.0, 0.0))
            .mark(hkw.mark.Surface)
        )
        environment_path = tmp_path / "white-environment.png"
        Image.new("RGB", (4, 2), (255, 255, 255)).save(environment_path)

        config = hkw.config()
        config.film.width = config.film.height = 64
        config.sampler.sample_count = 256
        config.sampler.seed = 17
        # The compiled square has half-width 1/sqrt(2). This close camera lets
        # columns 3-7 hit the sheet at about 71-73 degrees instead of the
        # background, while the center patch is nearly normal incidence.
        config.sensor = Perspective(location=(0, 0, 0.18), fov=150.0)
        config.emitters = [Envmap(filename=environment_path)]
        config.environment_visible = True

        def render(specular_reflectance, specular_transmittance, name):
            material = hkw.material.ThinDielectric(
                color="blue",
                specular_reflectance=specular_reflectance,
                specular_transmittance=specular_transmittance,
            )
            result = hkw.render(
                layer.channel(material=material),
                config,
                filename=tmp_path / f"{name}.exr",
                backend="mitsuba",
            )
            return np.asarray(result.image)[..., :3]

        low_reflectance = render(0.2, 0.6, "low-reflectance")
        high_reflectance = render(0.8, 0.6, "high-reflectance")
        low_reflection_only = render(0.2, 0.0, "low-reflection-only")
        high_reflection_only = render(0.8, 0.0, "high-reflection-only")
        low_transmittance = render(0.5, 0.2, "low-transmittance")
        high_transmittance = render(0.5, 0.8, "high-transmittance")
        reflection_reference = render(0.5, 0.0, "transmission-reflection-reference")

        center = (30, 30, 35, 35)
        grazing = (30, 3, 35, 8)

        def patch(image, area):
            y0, x0, y1, x1 = area
            return image[y0:y1, x0:x1].mean(axis=(0, 1))

        low_reflection_center = patch(low_reflection_only, center)
        high_reflection_center = patch(high_reflection_only, center)
        low_reflection_grazing = patch(low_reflection_only, grazing)
        high_reflection_grazing = patch(high_reflection_only, grazing)

        # A reflectance-only render isolates the white environment reflection;
        # the edge response also proves those grazing-angle samples hit glass.
        assert high_reflection_center.mean() > low_reflection_center.mean() * 2.5
        assert high_reflection_grazing.mean() > low_reflection_grazing.mean() * 2.5
        assert low_reflection_grazing.mean() > low_reflection_center.mean() * 1.5

        low_transmission_component = low_reflectance - low_reflection_only
        high_transmission_component = high_reflectance - high_reflection_only
        np.testing.assert_allclose(
            patch(high_transmission_component, center),
            patch(low_transmission_component, center),
            rtol=0.15,
            atol=0.01,
        )

        low_transmission_component = low_transmittance - reflection_reference
        high_transmission_component = high_transmittance - reflection_reference
        assert (
            patch(high_transmission_component, center)[2]
            > patch(low_transmission_component, center)[2] * 2.0
        )
        np.testing.assert_allclose(
            patch(high_transmittance, center)[0],
            patch(low_transmittance, center)[0],
            rtol=0.15,
            atol=0.01,
        )

    def test_mitsuba_smooth_dielectric_tint_is_rgb_transmittance(self):
        from hakowan.backends.mitsuba.bsdf import generate_dielectric_bsdf_config
        from hakowan.backends.mitsuba.render import ensure_variant

        ensure_variant()
        bsdf = generate_dielectric_bsdf_config(
            _box_mesh(),
            hkw.material.Dielectric(color="blue", specular_transmittance=0.5),
        )
        assert bsdf["type"] == "dielectric"
        assert bsdf["specular_transmittance"]["value"] == pytest.approx([0.0, 0.0, 0.5])
        mi.load_dict(bsdf)
        clear = generate_dielectric_bsdf_config(_box_mesh(), hkw.material.Dielectric())
        assert clear["specular_transmittance"] == 1.0

    def test_mitsuba_thin_dielectric_tint_is_rgb_transmittance(self):
        from hakowan.backends.mitsuba.bsdf import generate_thin_dielectric_bsdf_config
        from hakowan.backends.mitsuba.render import ensure_variant
        from hakowan.grammar.channel.material import ThinDielectric

        ensure_variant()
        bsdf = generate_thin_dielectric_bsdf_config(
            _box_mesh(),
            ThinDielectric(color="blue", specular_transmittance=0.5),
        )

        assert bsdf["specular_transmittance"]["value"] == pytest.approx([0.0, 0.0, 0.5])
        mi.load_dict(bsdf)

    def test_mitsuba_rough_dielectric_tint_is_rgb_transmittance(self):
        from hakowan.backends.mitsuba.bsdf import generate_rough_dielectric_bsdf_config
        from hakowan.backends.mitsuba.render import ensure_variant
        from hakowan.grammar.channel.material import RoughDielectric

        ensure_variant()
        bsdf = generate_rough_dielectric_bsdf_config(
            _box_mesh(),
            RoughDielectric(color="blue", alpha=0.2, specular_transmittance=0.5),
        )

        assert bsdf["specular_transmittance"]["value"] == pytest.approx([0.0, 0.0, 0.5])
        mi.load_dict(bsdf)

    def test_mitsuba_thin_dielectric_no_background_stays_tinted_transmission(self):
        from hakowan.backends.mitsuba.bsdf import generate_thin_dielectric_bsdf_config
        from hakowan.backends.mitsuba.render import ensure_variant

        ensure_variant()
        bsdf = generate_thin_dielectric_bsdf_config(
            _box_mesh(),
            hkw.material.ThinDielectric(
                color="white", specular_reflectance=0.5, specular_transmittance=1.0
            ),
        )
        assert bsdf["type"] == "thindielectric"
        assert bsdf["specular_reflectance"] == pytest.approx(0.5)
        mi.load_dict(bsdf)

    def test_mitsuba_untinted_rough_dielectric_preserves_scalar_transmittance(self):
        from hakowan.backends.mitsuba.bsdf import generate_rough_dielectric_bsdf_config
        from hakowan.backends.mitsuba.render import ensure_variant
        from hakowan.grammar.channel.material import RoughDielectric

        ensure_variant()
        bsdf = generate_rough_dielectric_bsdf_config(
            _box_mesh(),
            RoughDielectric(alpha=0.2, specular_transmittance=1.2),
        )

        assert bsdf["specular_transmittance"] == pytest.approx(1.2)
        mi.load_dict(bsdf)

    @pytest.mark.parametrize(
        "material_type",
        [
            hkw.material.Dielectric,
            hkw.material.ThinDielectric,
            hkw.material.RoughDielectric,
        ],
    )
    def test_mitsuba_tinted_dielectric_preserves_transmittance_above_one(
        self, triangle, material_type
    ):
        from hakowan.backends.mitsuba.bsdf import generate_bsdf_config
        from hakowan.backends.mitsuba.render import ensure_variant

        ensure_variant()
        material = material_type(color=(0.5, 0.0, 1.0), specular_transmittance=1.2)
        scene = hkw.compile(hkw.layer(triangle).channel(material=material))
        bsdf = mi.load_dict(generate_bsdf_config(scene.views[0]))

        # sRGB 0.5 decodes to about 0.214 before applying the strength.
        transmittance = np.asarray(mi.traverse(bsdf)["specular_transmittance.value"])
        np.testing.assert_allclose(transmittance, [0.25684937, 0.0, 1.2], rtol=1e-6)

    @pytest.mark.parametrize(
        "material_type",
        [
            hkw.material.Dielectric,
            hkw.material.ThinDielectric,
            hkw.material.RoughDielectric,
        ],
    )
    def test_mitsuba_two_sided_glass_keeps_native_front_and_back(
        self, triangle, material_type
    ):
        from hakowan.backends.mitsuba.bsdf import generate_bsdf_config
        from hakowan.backends.mitsuba.render import ensure_variant

        ensure_variant()
        layer = hkw.layer(triangle).channel(material=material_type(two_sided=True))
        bsdf = mi.load_dict(generate_bsdf_config(hkw.compile(layer)[0]))
        assert bsdf.flags() & mi.BSDFFlags.FrontSide
        assert bsdf.flags() & mi.BSDFFlags.BackSide

    def test_mitsuba_medium_sigma_t_is_rgb_extinction(self, triangle):
        from hakowan.backends.mitsuba.medium import generate_medium_config
        from hakowan.backends.mitsuba.render import ensure_variant

        ensure_variant()
        material = hkw.material.Dielectric(
            medium=hkw.material.Medium(albedo=0.0, sigma_t=(0.8, 0.2, 0.05), scale=1.5)
        )
        scene = hkw.compiler.compile(hkw.layer(triangle).channel(material=material))

        medium = generate_medium_config(scene.views[0])
        assert medium["albedo"] == 0.0
        assert medium["scale"] == pytest.approx(1.5)
        assert medium["sigma_t"] == {
            "type": "rgb",
            "value": [0.8, 0.2, 0.05],
        }
        full_scene = generate_base_config(hkw.config()) | generate_scene_config(scene)
        mi.load_dict(full_scene)

    def test_mitsuba_medium_sigma_t_above_one_normalizes_into_scale(self, triangle):
        from hakowan.backends.mitsuba.medium import generate_medium_config
        from hakowan.backends.mitsuba.render import ensure_variant

        ensure_variant()
        material = hkw.material.Dielectric(
            medium=hkw.material.Medium(albedo=0.0, sigma_t=(2.0, 0.5, 0.1), scale=1.5)
        )
        scene = hkw.compiler.compile(hkw.layer(triangle).channel(material=material))
        medium = generate_medium_config(scene.views[0])
        assert medium["sigma_t"]["value"] == pytest.approx([1.0, 0.25, 0.05])
        assert medium["scale"] == pytest.approx(1.5 * 2.0)
        full_scene = generate_base_config(hkw.config()) | generate_scene_config(scene)
        mi.load_dict(full_scene)

    def test_mitsuba_uses_mitchell_reconstruction_filter_by_default(self):
        from hakowan.backends.mitsuba.render import ensure_variant

        ensure_variant()
        film = mi.load_dict(generate_base_config(hkw.config())["camera"]["film"])

        assert "MitchellNetravaliFilter" in str(film.rfilter())

    @pytest.mark.parametrize("with_passes", [False, True], ids=["beauty", "aov"])
    def test_mitsuba_mitchell_bounds_float_alpha(self, with_passes, tmp_path):
        from hakowan.setup.emitter import Directional
        from hakowan.setup.sensor import Orthographic

        config = hkw.config()
        config.film.width = config.film.height = 32
        config.sampler.sample_count = 64
        config.sensor = Orthographic(location=(0, 0, 5), scale=2.6)
        config.emitters = [Directional(intensity=12.0)]
        if with_passes:
            config.render_passes = {"albedo", "normal"}

        layer = hkw.layer(_box_mesh()).material("Diffuse", "white")
        output = tmp_path / "silhouette.exr"
        result = hkw.render(layer, config, filename=output, backend="mitsuba")
        rgba = np.asarray(result.image)
        rgb, alpha = rgba[..., :3], rgba[..., 3]

        assert alpha.min() == 0.0
        assert alpha.max() == 1.0
        assert np.any((0.0 < alpha) & (alpha < 1.0))
        assert rgb.min() < 0.0  # Signed reconstruction detail is preserved.
        assert rgb.max() > 1.0  # HDR highlights are preserved.

        exr_paths = [output]
        if with_passes:
            exr_paths.extend(
                [tmp_path / "silhouette_albedo.exr", tmp_path / "silhouette_normal.exr"]
            )
        for path in exr_paths:
            exr_alpha = np.asarray(mi.Bitmap(str(path)))[..., 3]
            assert exr_alpha.min() == 0.0
            assert exr_alpha.max() == 1.0
            np.testing.assert_allclose(exr_alpha, alpha, rtol=0.0, atol=3e-4)

    def test_mitsuba_derives_requested_passes_without_mutating_config(
        self, triangle, tmp_path
    ):
        config = hkw.config()
        config.film.width = 16
        config.film.height = 16
        config.render_passes = {"albedo"}
        integrator = config.integrator
        output = tmp_path / "passes.png"

        result = hkw.render(
            hkw.layer(triangle), config, filename=output, backend="mitsuba"
        )

        albedo = tmp_path / "passes_albedo.png"
        assert config.integrator is integrator
        assert albedo.is_file()
        assert result.outputs["albedo"] == albedo

    def test_mitsuba_aov_names_include_beauty_prefix(self, triangle):
        from hakowan.backends.mitsuba.render import ensure_variant
        from hakowan.setup.integrator import AOV, Path

        ensure_variant()
        config = hkw.config()
        config.integrator = AOV(aovs=["position:position"], integrator=Path())
        config.albedo = True
        scene_config = generate_base_config(config)
        scene_config |= generate_scene_config(hkw.compile(hkw.layer(triangle)))

        scene = mi.load_dict(scene_config)

        assert list(scene.integrator().aov_names()) == [
            "integrator.R",
            "integrator.G",
            "integrator.B",
            "integrator.A",
            "position.X",
            "position.Y",
            "position.Z",
            "albedo.R",
            "albedo.G",
            "albedo.B",
        ]

    def test_mitsuba_custom_vector_aov_does_not_shift_albedo(self, triangle, tmp_path):
        from PIL import Image
        from hakowan.setup.integrator import AOV, Path

        config = hkw.config()
        config.film.width = 32
        config.film.height = 32
        config.integrator = AOV(aovs=["position:position"], integrator=Path())
        config.albedo = True
        output = tmp_path / "custom-aov.png"

        hkw.render(
            hkw.layer(triangle).material("Diffuse", "red"),
            config,
            filename=output,
            backend="mitsuba",
        )

        pixels = np.asarray(
            Image.open(tmp_path / "custom-aov_albedo.png").convert("RGBA")
        )
        opaque = pixels[..., 3] > 250
        assert np.all(pixels[opaque, 0] >= 253)
        assert np.all(pixels[opaque, 1:3] == 0)

    def test_bare_aov_beauty_is_rgba_not_auxiliary_channels(self, triangle, tmp_path):
        """AOV.integrator defaults to None and must not be read as color.

        Mitsuba omits integrator.R/G/B/A unless a nested integrator is set. Treating
        other channels as RGBA returns position data instead of beauty.
        """
        from PIL import Image
        from hakowan.backends.mitsuba.render import _beauty_rgba_indexes
        from hakowan.setup.integrator import AOV

        assert _beauty_rgba_indexes(
            [
                "integrator.R",
                "integrator.G",
                "integrator.B",
                "integrator.A",
                "position.X",
                "position.Y",
                "position.Z",
            ],
            7,
        ) == (0, 1, 2, 3)
        assert _beauty_rgba_indexes([], 4) == (0, 1, 2, 3)
        with pytest.raises(RuntimeError, match="no beauty"):
            _beauty_rgba_indexes(["position.X", "position.Y", "position.Z"], 3)

        config = hkw.config()
        config.film.width = 32
        config.film.height = 32
        config.integrator = AOV(aovs=["position:position"])
        config.albedo = True
        output = tmp_path / "bare-aov.png"
        scene_config = generate_base_config(config)
        scene_config |= generate_scene_config(hkw.compile(hkw.layer(triangle)))
        names = list(mi.load_dict(scene_config).integrator().aov_names())
        assert names[:4] == [
            "integrator.R",
            "integrator.G",
            "integrator.B",
            "integrator.A",
        ]

        result = hkw.render(
            hkw.layer(triangle).material("Diffuse", "red"),
            config,
            filename=output,
            backend="mitsuba",
        )
        beauty = np.asarray(result.image)
        assert beauty.shape == (32, 32, 4)
        opaque = beauty[..., 3] > 0.5
        assert np.any(opaque)
        assert float(beauty[opaque, 0].min()) > float(beauty[opaque, 1:3].max())

        pixels = np.asarray(
            Image.open(tmp_path / "bare-aov_albedo.png").convert("RGBA")
        )
        albedo_opaque = pixels[..., 3] > 250
        assert np.all(pixels[albedo_opaque, 0] >= 253)
        assert np.all(pixels[albedo_opaque, 1:3] == 0)

    def test_mitsuba_composites_semantic_overlays(self, triangle, tmp_path):
        from PIL import Image

        layer = (
            hkw.layer(triangle)
            .material(
                "Diffuse",
                hkw.texture.ScalarField(
                    hkw.attribute("vertex_data", unit="m"),
                    legend=hkw.Legend(title="Distance", width=120),
                ),
            )
            .annotate("Mitsuba", background="black")
        )
        figure = hkw.figure(layer).output(width=200, height=160)
        output = tmp_path / "overlay.png"

        hkw.render(figure, filename=output, backend="mitsuba")

        with Image.open(output) as image:
            assert image.size == (200, 160)
            assert image.mode == "RGBA"
            assert np.asarray(image)[:, :80, 3].min() == 0

    def test_mitsuba_cropped_film_projects_callouts_to_crop_pixels(self, tmp_path):
        from PIL import Image
        from hakowan.common.overlay import _project_world_annotations
        from hakowan.setup.sensor import Orthographic

        layer = hkw.layer(_box_mesh()).annotate(
            hkw.WorldAnnotation("crop", position=(0.0, 0.0, 0.5), arrow=False)
        )
        config = hkw.config()
        config.film.width, config.film.height = 240, 160
        config.film.crop_offset = np.array([20, 10], dtype=np.uint32)
        config.film.crop_size = np.array([160, 100], dtype=np.uint32)
        config.sensor = Orthographic(
            scale=2.6,
            location=(0, 0, 4),
            target=(0, 0, 0),
            up=(0, 1, 0),
        )
        compiled = hkw.prepare_scene(hkw.compile(layer), config)
        projected = _project_world_annotations(
            compiled.world_annotations,
            (160, 100),
            sensor=config.sensor,
            world_to_camera=None,
            projection=None,
            film_size=(240, 160),
            crop_offset=(20, 10),
        )
        assert projected[0][1:] == pytest.approx((100, 70))

        output = tmp_path / "crop.png"
        hkw.render(layer, config, filename=output, backend="mitsuba")
        with Image.open(output) as image:
            assert image.size == (160, 100)

    def test_mitsuba_occlusion_epsilon_does_not_grow_with_camera_distance(self):
        from hakowan.backends.mitsuba.render import _visible_world_annotations
        from hakowan.setup.sensor import Orthographic

        mesh = lagrange.SurfaceMesh()
        mesh.add_vertices(
            np.array([[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [0.0, 1.0, 0.0]])
        )
        mesh.add_triangle(0, 1, 2)
        layer = hkw.layer(mesh).annotate(
            hkw.WorldAnnotation("occluded", position=(0.0, 0.0, -0.02))
        )
        config = hkw.config()
        config.film.width = config.film.height = 64
        config.sensor = Orthographic(
            location=(0.0, 0.0, 500.0),
            target=(0.0, 0.0, 0.0),
            up=(0.0, 1.0, 0.0),
            scale=2.0,
            near_clip=0.01,
            far_clip=1000.0,
        )
        scene = hkw.prepare_scene(hkw.compile(layer), config)
        mi_scene = mi.load_dict(
            generate_base_config(config) | generate_scene_config(scene)
        )

        visible = _visible_world_annotations(
            mi_scene, config.sensor, scene.world_annotations, scene
        )

        assert visible == []

    def test_point_mark_anchor_is_not_occluded_by_its_own_glyph(self):
        from hakowan.backends.mitsuba.render import _visible_world_annotations

        mesh = lagrange.SurfaceMesh()
        mesh.add_vertex([0.0, 0.0, 0.0])
        layer = hkw.layer(mesh, mark=hkw.mark.Point).annotate(
            hkw.WorldAnnotation("point", position=(0.0, 0.0, 0.0))
        )
        config = hkw.config()
        scene = hkw.prepare_scene(hkw.compile(layer), config)
        mi_scene = mi.load_dict(
            generate_base_config(config) | generate_scene_config(scene)
        )

        visible = _visible_world_annotations(
            mi_scene, config.sensor, scene.world_annotations, scene
        )

        assert [annotation.text for annotation in visible] == ["point"]

    @pytest.mark.parametrize("camera_type", ["orthographic", "perspective"])
    def test_mitsuba_box_callouts_use_camera_first_hit(self, camera_type, tmp_path):
        from PIL import Image
        from hakowan.backends.mitsuba.render import (
            MitsubaBackend,
            _visible_world_annotations,
        )
        from hakowan.common.overlay import _project_world_annotations
        from hakowan.setup.sensor import Orthographic, Perspective

        mesh = _box_mesh()
        anchors = {
            "Front": (0, 0, 0.5),
            "Right": (0.5, 0, 0),
            "Top": (0, 0.5, 0),
            "Back": (0, 0, -0.5),
            "Left": (-0.5, 0, 0),
            "Bottom": (0, -0.5, 0),
            "Near surface": (0, 0, 0.50001),
        }
        layer = hkw.layer(mesh)
        for name, position in anchors.items():
            layer = layer.annotate(
                hkw.WorldAnnotation(
                    name,
                    position=position,
                    color="blue" if name in {"Back", "Left", "Bottom"} else "red",
                    font_size=11,
                    background=None,
                )
            )
        scene = hkw.compile(layer)
        config = hkw.config()
        config.film.width, config.film.height = 240, 160
        config.sampler.sample_count = 4
        common = dict(location=(3, 2.4, 4), target=(0, 0, 0), up=(0, 1, 0))
        config.sensor = (
            Orthographic(scale=2.6, **common)
            if camera_type == "orthographic"
            else Perspective(fov=46, fov_axis="y", **common)
        )
        mi_scene = mi.load_dict(
            generate_base_config(config) | generate_scene_config(scene)
        )
        visible = _visible_world_annotations(
            mi_scene, config.sensor, scene.world_annotations, scene
        )
        assert {item.text for item in visible} == {
            "Front",
            "Right",
            "Top",
            "Near surface",
        }

        if camera_type == "orthographic":
            output = tmp_path / "box.png"
            MitsubaBackend().render(scene, config, filename=output)
            with Image.open(output) as image:
                pixels = np.asarray(image.convert("RGB"))
            assert not np.any(
                (pixels[..., 2] > 240) & (pixels[..., 0] < 10) & (pixels[..., 1] < 10)
            )
            projected = _project_world_annotations(
                scene.world_annotations,
                (240, 160),
                sensor=config.sensor,
                world_to_camera=None,
                projection=None,
            )
            for annotation, x, y in projected:
                ix, iy = round(x), round(y)
                area = pixels[iy - 2 : iy + 3, ix - 2 : ix + 3]
                red = (area[..., 0] > 230) & (area[..., 1] < 30) & (area[..., 2] < 30)
                if annotation.text in {"Front", "Right", "Top"}:
                    assert red.any(), annotation.text

    @pytest.mark.parametrize("camera_type", ["orthographic", "perspective"])
    def test_mitsuba_box_label_clears_rendered_silhouette(self, camera_type, tmp_path):
        from PIL import Image
        from hakowan.backends.mitsuba.render import MitsubaBackend
        from hakowan.setup.sensor import Orthographic, Perspective

        layer = hkw.layer(_box_mesh()).annotate(
            hkw.WorldAnnotation(
                "Front face",
                position=(0, 0, 0.5),
                color="black",
                font_size=14,
                background="#ff00ff",
                padding=4,
            )
        )
        config = hkw.config()
        config.film.width, config.film.height = 320, 240
        config.sampler.sample_count = 4
        common = dict(location=(0, 0, 4), target=(0, 0, 0), up=(0, 1, 0))
        config.sensor = (
            Orthographic(scale=2.6, **common)
            if camera_type == "orthographic"
            else Perspective(fov=46, fov_axis="y", **common)
        )
        output = tmp_path / "box-label.png"
        image = MitsubaBackend().render(hkw.compile(layer), config, filename=output)
        silhouette = np.asarray(image)[..., 3] > 0.99
        with Image.open(output) as rendered:
            pixels = np.asarray(rendered.convert("RGB"))
        label_background = (
            (pixels[..., 0] > 240) & (pixels[..., 1] < 15) & (pixels[..., 2] > 240)
        )
        assert label_background.any()
        assert not np.any(label_background & silhouette)

    def test_mitsuba_cube_roof_is_lit_across_sharp_edges(self):
        from hakowan.setup.sensor import Orthographic

        config = hkw.config()
        config.film.width, config.film.height = 240, 160
        config.sampler.sample_count = 4
        config.sensor = Orthographic(location=(1, 1, 5), scale=2)
        image = np.asarray(
            hkw.render(
                hkw.layer(_box_mesh()).material("Diffuse", "orange"),
                config,
                backend="mitsuba",
            ).image
        )

        # Both points are on the roof: missing feature-angle normals made its
        # far half black even though the near half was lit by the environment.
        assert image[28, 120, 0] > 0.1
        assert image[37, 120, 0] > 0.1

    def test_mitsuba_callout_can_be_hidden_by_another_shape(self):
        from hakowan.backends.mitsuba.render import _visible_world_annotations
        from hakowan.compiler.overlay import CompiledWorldAnnotation
        from hakowan.setup.sensor import Orthographic

        config = hkw.config()
        config.film.width, config.film.height = 180, 120
        config.sensor = Orthographic(
            location=(0, 0, 5),
            target=(0, 0, 0),
            scale=2,
        )
        scene_config = generate_base_config(config)
        scene_config["front"] = {
            "type": "cube",
            "to_world": mi.ScalarTransform4f().translate([0, 0, 0.5])
            @ mi.ScalarTransform4f().scale([0.5, 0.5, 0.1]),
        }
        scene_config["back"] = {
            "type": "cube",
            "to_world": mi.ScalarTransform4f().translate([0, 0, -0.5])
            @ mi.ScalarTransform4f().scale([0.5, 0.5, 0.1]),
        }
        annotations = [
            CompiledWorldAnnotation(
                text=name,
                position=(0, 0, z),
                layer=layer,
                cell=None,
                color=(1, 0, 0),
                font_size=11,
                background=None,
                padding=0,
            )
            for name, z, layer in (("front", 0.6, 0), ("back", -0.4, 1))
        ]
        visible = _visible_world_annotations(
            mi.load_dict(scene_config), config.sensor, annotations
        )
        assert [item.text for item in visible] == ["front"]

    def test_mitsuba_point_scalar_colors_are_decoded_once(self, triangle):
        from hakowan.common.color import srgb_to_linear

        layer = (
            hkw.layer(triangle)
            .mark("Point")
            .material(
                "Principled",
                hkw.texture.ScalarField("vertex_data", colormap=["#808080", "#808080"]),
            )
        )

        scene_config = generate_scene_config(hkw.compile(layer))
        expected = srgb_to_linear(128 / 255)
        for shape in scene_config.values():
            bsdf = next(
                value for key, value in shape.items() if key.startswith("bsdf_")
            )
            np.testing.assert_allclose(
                bsdf["base_color"]["value"], [expected] * 3, rtol=0, atol=1e-7
            )

    def test_mitsuba_checkerboard_size_is_cell_count(self, triangle):
        import mitsuba as mi
        from hakowan.backends.mitsuba.texture import generate_checker_board_config

        checker = hkw.texture.Checkerboard(
            texture1=hkw.texture.Uniform(color="white"),
            texture2=hkw.texture.Uniform(color="black"),
            size=4,
        )
        texture = mi.load_dict(generate_checker_board_config(triangle, checker, True))

        samples = []
        for u in (0.125, 0.375, 0.625, 0.875):
            interaction = mi.SurfaceInteraction3f()
            interaction.uv = mi.Point2f(u, 0.125)
            samples.append(float(texture.eval(interaction)[0]))

        np.testing.assert_allclose(samples, [1.0, 0.0, 1.0, 0.0])

    @pytest.mark.parametrize("ext", [".png", ".webp", ".jpg", ".tif", ".bmp"])
    def test_mitsuba_writes_pillow_formats(self, triangle, tmp_path, ext):
        """Non-EXR output is encoded by Pillow, so any Pillow format works."""
        from PIL import Image

        config = hkw.config()
        config.film.width = config.film.height = 16
        base = hkw.layer().data(triangle).mark(hkw.mark.Surface)
        out = tmp_path / f"img{ext}"
        result = hkw.render(base, config, filename=out, backend="mitsuba")
        assert result.path == out
        assert out.exists() and out.stat().st_size > 0
        with Image.open(out) as im:
            assert im.size == (16, 16)

    def test_mitsuba_unsupported_format_raises(self, triangle, tmp_path):
        config = hkw.config()
        config.film.width = config.film.height = 16
        base = hkw.layer().data(triangle).mark(hkw.mark.Surface)
        with pytest.raises(ValueError, match="Unsupported output image format"):
            hkw.render(base, config, filename=tmp_path / "img.xyz", backend="mitsuba")

    def test_point_cloud(self, triangle):
        mesh = triangle
        base = hkw.layer().data(mesh).mark(hkw.mark.Point)

        scene = hkw.compiler.compile(base)
        scene_config = generate_scene_config(scene)
        assert len(scene_config) == 3

        for shape_id, shape in scene_config.items():
            assert shape["type"] == "sphere"
            assert shape["radius"] > 0
            for key, value in shape.items():
                if key.startswith("bsdf"):
                    assert value["type"] == "plastic"

    def test_curve_scalar_field_color_groups_constant_paths_and_renders(self, tmp_path):
        layer = _curve_layer([0, 0, 1, 1], categories=True)
        scene_config = generate_scene_config(hkw.compiler.compile(layer))

        assert len(scene_config) == 2
        shapes = list(scene_config.values())
        bsdfs = [shape["bsdf"] for shape in shapes]
        assert all(shape["type"] == "linearcurve" for shape in shapes)
        assert all(bsdf["type"] == "principled" for bsdf in bsdfs)
        colors = {tuple(bsdf["base_color"]["value"]) for bsdf in bsdfs}
        assert len(colors) == 2

        config = hkw.config()
        config.film.width = config.film.height = 16
        output = tmp_path / "curve-colors.png"
        result = hkw.render(layer, config, filename=output, backend="mitsuba")
        assert result.image is not None
        assert tuple(result.image.shape[:2]) == (16, 16)

    def test_facet_scalar_field_expands_to_curve_vertices(self, tmp_path, caplog):
        layer = _facet_curve_layer([0, 1], categories=True)
        config = hkw.config()
        config.film.width = config.film.height = 16

        caplog.set_level(logging.WARNING, logger="hakowan")
        scene_config = generate_scene_config(hkw.compiler.compile(layer))

        assert "facet-domain material attribute(s) path_id" in caplog.text
        assert len(scene_config) == 2
        shapes = list(scene_config.values())
        colors = {tuple(shape["bsdf"]["base_color"]["value"]) for shape in shapes}
        assert len(colors) == 2

        output = tmp_path / "facet-curve-colors.png"
        result = hkw.render(layer, config, filename=output, backend="mitsuba")
        assert result.image is not None
        assert tuple(result.image.shape[:2]) == (16, 16)

    def test_hair_material_renders_on_edge_derived_curve(self, triangle, tmp_path):
        layer = (
            hkw.layer(triangle)
            .mark(hkw.mark.Curve)
            .channel(material=hkw.material.Hair(), size=0.02)
        )
        scene_config = generate_scene_config(hkw.compiler.compile(layer))

        assert scene_config
        assert all(shape["bsdf"]["type"] == "hair" for shape in scene_config.values())

        config = hkw.config()
        config.film.width = config.film.height = 16
        output = tmp_path / "hair-curve.png"
        result = hkw.render(layer, config, filename=output, backend="mitsuba")
        assert result.image is not None
        assert tuple(result.image.shape[:2]) == (16, 16)
        assert output.is_file()

    def test_mitsuba_curve_centerline_anchor_is_not_self_occluded(self):
        from hakowan.backends.mitsuba.render import (
            _visible_world_annotations,
            generate_base_config,
        )
        from hakowan.setup.sensor import Orthographic

        mi.set_variant("scalar_rgb")
        mesh = lagrange.SurfaceMesh()
        mesh.add_vertices(np.array([[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]))
        mesh.add_polygons(np.array([[0, 1]], dtype=np.uint32))
        layer = (
            hkw.layer(mesh)
            .mark(hkw.mark.Curve)
            .channel(material=hkw.material.Diffuse("red"), size=0.1)
            .annotate(hkw.WorldAnnotation("curve", (0.0, 0.0, 0.0)))
        )
        compiled = hkw.compiler.compile(layer)
        config = hkw.config()
        config.film.width = config.film.height = 32
        config.sensor = Orthographic(
            scale=4.0, location=(0.0, 0.0, 3.0), target=(0.0, 0.0, 0.0)
        )
        mi_scene = mi.load_dict(
            generate_base_config(config) | generate_scene_config(compiled)
        )

        visible = _visible_world_annotations(
            mi_scene, config.sensor, compiled.world_annotations, compiled
        )

        assert visible == compiled.world_annotations

    @pytest.mark.parametrize(
        "grouped", [False, True], ids=["uniform", "material_groups"]
    )
    def test_mitsuba_curve_anchor_is_occluded_by_other_segment_in_same_layer(
        self, grouped
    ):
        from hakowan.backends.mitsuba.render import _visible_world_annotations
        from hakowan.setup.sensor import Orthographic

        mi.set_variant("scalar_rgb")
        layer = _curve_layer([0, 0, 1, 1], categories=True)
        if not grouped:
            layer = layer.channel(material=hkw.material.Diffuse("red"))
        layer = layer.annotate(hkw.WorldAnnotation("rear", (0.0, 0.0, 0.0))).annotate(
            hkw.WorldAnnotation("front", (0.0, 0.0, 0.4))
        )
        compiled = hkw.compiler.compile(layer)
        config = hkw.config()
        config.film.width = config.film.height = 32
        config.sensor = Orthographic(
            scale=4.0, location=(0.0, 0.0, 3.0), target=(0.0, 0.0, 0.0)
        )
        scene = mi.load_dict(
            generate_base_config(config) | generate_scene_config(compiled)
        )

        visible = _visible_world_annotations(
            scene, config.sensor, compiled.world_annotations, compiled
        )

        assert [annotation.text for annotation in visible] == ["front"]

    def test_curve_scalar_field_color_rejects_values_varying_on_edge(self):
        layer = _curve_layer([0, 1, 2, 2], categories=False)
        with pytest.raises(NotImplementedError, match="constant across each mesh edge"):
            generate_scene_config(hkw.compiler.compile(layer))

    def test_point_cloud_with_size(self, triangle):
        mesh = triangle
        mesh.create_attribute(
            "size",
            element=lagrange.AttributeElement.Vertex,
            usage=lagrange.AttributeUsage.Scalar,
            initial_values=np.array([1, 2, 3], dtype=np.float32),
        )
        base = hkw.layer().data(mesh)
        l0 = base.mark(hkw.mark.Point).channel(size="size")
        l1 = base.mark(hkw.mark.Surface)
        scene = hkw.compiler.compile(l0 + l1)
        generate_scene_config(scene)

    def test_identity_colormap(self, triangle):
        mesh = triangle
        mesh.create_attribute(
            "color",
            element=lagrange.AttributeElement.Vertex,
            usage=lagrange.AttributeUsage.Color,
            initial_values=np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]]),
        )
        base = hkw.layer(mesh).channel(
            material=hkw.material.Diffuse(
                reflectance=hkw.texture.ScalarField(data="color", colormap="identity")
            )
        )
        scene = hkw.compiler.compile(base)
        generate_scene_config(scene)


class TestBackSide:
    @staticmethod
    def _surface_layer(front_color, back_color):
        mesh = lagrange.SurfaceMesh()
        mesh.add_vertices(np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float64))
        mesh.add_triangles(np.array([[0, 1, 2]], dtype=np.uint32))
        front = hkw.material.Diffuse(front_color)
        front.back_side = hkw.material.Diffuse(back_color)
        return hkw.layer(mesh).mark(hkw.mark.Surface).channel(material=front)

    def test_back_side_twosided_split(self):
        layer = self._surface_layer("red", "blue")
        scene_config = generate_scene_config(hkw.compiler.compile(layer))
        shape = list(scene_config.values())[0]
        bsdf = shape["bsdf"]
        assert bsdf["type"] == "twosided"
        children = [v for v in bsdf.values() if isinstance(v, dict)]
        assert len(children) == 2
        front_color = list(children[0]["reflectance"]["value"])
        back_color = list(children[1]["reflectance"]["value"])
        assert front_color != back_color

    def test_back_side_ignored_per_primitive(self):
        # The per-primitive path can't pair a back face with the per-facet BSDF
        # dict, so back_side is dropped (with a warning) and a single BSDF stays.
        from hakowan.backends.mitsuba.bsdf import generate_bsdf_config

        layer = self._surface_layer("red", "blue")
        view = hkw.compiler.compile(layer)[0]
        config = generate_bsdf_config(view, is_primitive=True)
        assert config["type"] == "diffuse"

    def test_hair_melanin_config(self):
        from hakowan.backends.mitsuba.bsdf import generate_hair_bsdf_config
        from hakowan.grammar.channel.material import Hair

        cfg = generate_hair_bsdf_config(Hair())
        assert cfg["type"] == "hair"
        assert "eumelanin" in cfg and "pheomelanin" in cfg
        assert "sigma_a" not in cfg

    def test_hair_constant_color_config(self):
        # A constant RGB color inverts to a hair absorption coefficient; a blue
        # target absorbs red most (largest sigma_a) and blue least.
        from hakowan.backends.mitsuba.bsdf import (
            _hair_sigma_a_from_colors,
            generate_hair_bsdf_config,
        )
        from hakowan.grammar.channel.material import Hair

        cfg = generate_hair_bsdf_config(Hair(color=[0.15, 0.35, 0.95]))
        assert "sigma_a" in cfg and "eumelanin" not in cfg
        sigma = list(cfg["sigma_a"]["value"])
        assert sigma[0] > sigma[2]  # red absorbed more than blue
        assert sigma == pytest.approx(
            _hair_sigma_a_from_colors([[0.15, 0.35, 0.95]], 0.3)
        )

    def test_hair_gradient_collapses_to_average_color(self):
        # A root/tip gradient can't be per-strand in Mitsuba: it collapses to a
        # single averaged absorption (still overriding melanin).
        from hakowan.backends.mitsuba.bsdf import generate_hair_bsdf_config
        from hakowan.grammar.channel.material import Hair

        cfg = generate_hair_bsdf_config(
            Hair(root_color=[0.02, 0.01, 0.005], tip_color=[0.9, 0.65, 0.3])
        )
        assert "sigma_a" in cfg and "eumelanin" not in cfg

    def test_environment_visibility_reaches_nested_mitsuba_integrator(self):
        config = hkw.config()
        config.depth = True
        config.environment_visible = True

        integrator = generate_base_config(config)["integrator"]

        assert integrator["hide_emitters"] is False
        assert integrator["integrator"]["hide_emitters"] is False


class TestPointOrientation:
    """Point-cloud discs oriented by a normal field.

    Regression: PCD-imported normals are frequently *not* unit length (observed
    magnitudes up to ~1400). ``rotation`` used to assume unit inputs, so a
    non-unit normal became a huge scale/shear instead of a rotation, producing
    giant degenerate disc triangles that made Mitsuba's BVH pathologically slow
    (an effective hang). The orientation transform must stay a bounded rotation.
    """

    @staticmethod
    def _matrix(transform) -> np.ndarray:
        return np.array(transform.matrix).reshape(4, 4)

    def test_rotation_normalizes_non_unit_inputs(self):
        from hakowan.backends.mitsuba.utils import rotation

        z = np.array([0.0, 0.0, 1.0])
        rng = np.random.default_rng(0)
        for _ in range(64):
            direction = rng.standard_normal(3)
            direction /= np.linalg.norm(direction)
            scaled = direction * rng.uniform(0.01, 1400.0)
            R = rotation(z, scaled)[:3, :3]
            # A genuine rotation: orthonormal, det 1, and maps +Z onto the
            # *normalized* target direction regardless of the input magnitude.
            np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-6)
            assert abs(np.linalg.det(R) - 1.0) < 1e-6
            np.testing.assert_allclose(R @ z, direction, atol=1e-6)

    def test_rotation_flips_antiparallel(self):
        from hakowan.backends.mitsuba.utils import rotation

        z = np.array([0.0, 0.0, 1.0])
        R = rotation(z, np.array([0.0, 0.0, -7.0]))[:3, :3]
        np.testing.assert_allclose(R @ z, [0.0, 0.0, -1.0], atol=1e-6)
        assert abs(np.linalg.det(R) - 1.0) < 1e-6

    def test_disc_transform_bounded_for_non_unit_normals(self):
        # Build a point cloud whose normals have wildly varying magnitude and
        # confirm every generated disc carries a bounded (radius-scaled) linear
        # transform — never the ~magnitude-scaled blowup that caused the hang.
        radius = 0.5
        mesh = lagrange.SurfaceMesh()
        mesh.add_vertices(np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float64))
        normals = np.array(
            [[0.0, 0.0, 1000.0], [300.0, 400.0, 0.0], [0.0, 0.0, -1400.0]],
            dtype=np.float64,
        )
        mesh.create_attribute(
            "normal",
            element=lagrange.AttributeElement.Vertex,
            usage=lagrange.AttributeUsage.Normal,
            initial_values=normals,
        )
        layer = (
            hkw.layer(mesh)
            .mark(hkw.mark.Point)
            .channel(
                size=radius,
                shape=hkw.channel.Shape(base_shape="disk", orientation="normal"),
            )
        )
        scene_config = generate_scene_config(hkw.compiler.compile(layer))
        discs = [s for s in scene_config.values() if s.get("type") == "ply"]
        assert len(discs) == mesh.num_vertices
        for shape in discs:
            linear = self._matrix(shape["to_world"])[:3, :3]
            column_scales = np.linalg.norm(linear, axis=0)
            # A correct disc transform is rotation × uniform scale: all three
            # column norms are equal and, once divided out, the remainder is
            # orthonormal. The pre-fix bug fed the un-normalized normal straight
            # into the Rodrigues terms, yielding an anisotropic ~magnitude-scaled
            # shear (hundreds of times larger) that fails both checks.
            scale = column_scales.mean()
            np.testing.assert_allclose(column_scales, scale, rtol=1e-4)
            R = linear / scale
            np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-4)
