from __future__ import annotations

import base64
import os
import re
import sys

import lagrange
import numpy as np
import pytest

import hakowan as hkw


def _triangle():
    mesh = lagrange.SurfaceMesh()
    mesh.add_vertices(np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]))
    mesh.add_triangle(0, 1, 2)
    return mesh


def _glb_from_html(path):
    match = re.search(
        r'GLB_DATA_URI\s*=\s*"data:model/gltf-binary;base64,([A-Za-z0-9+/=]+)"',
        path.read_text(encoding="utf-8"),
    )
    assert match
    return base64.b64decode(match.group(1))


@pytest.fixture(scope="module")
def playwright_browser():
    playwright = pytest.importorskip("playwright.sync_api")
    try:
        with playwright.sync_playwright() as runtime:
            browser = runtime.chromium.launch(headless=True)
            browser.close()
    except playwright.Error as exc:
        pytest.skip(f"Playwright Chromium is unavailable: {exc}")


def test_figure_fluent_scene_settings_are_immutable(tmp_path):
    layer = hkw.layer(_triangle())
    base = hkw.figure(layer)
    figure = (
        base.camera("perspective", eye=(2.0, 3.0, 4.0), fov=35.0)
        .light("point", position=(1.0, 2.0, 3.0), color="red", intensity=4.0)
        .light("directional", direction=(0.0, 0.0, -1.0), intensity=2.0)
        .environment(tmp_path / "studio.exr", scale=0.5, visible=True)
        .output(
            width=640,
            height=360,
            background="light",
            passes=("beauty", "depth", "normal"),
            sampler_seed=9,
        )
    )

    assert base.scene.camera is None
    assert figure.layer is layer
    assert isinstance(figure.scene.camera, hkw.PerspectiveCamera)
    assert len(figure.scene.lights) == 2
    assert figure.scene.output.width == 640

    config = figure.to_config()
    assert tuple(config.sensor.location) == (2.0, 3.0, 4.0)
    assert config.film.width == 640 and config.film.height == 360
    assert config.render_passes == {"depth", "normal"}
    assert config.sampler.seed == 9
    assert config.background == "light"
    assert config.environment_visible
    assert len(config.emitters) == 3  # environment + point + directional


def test_black_background_matches_webgl_observation_and_raster_compositor(
    playwright_browser,
):
    from hakowan.common.overlay import composite_overlays
    from PIL import Image

    figure = hkw.figure(hkw.layer(_triangle())).output(
        width=96, height=64, background="black"
    )
    assert figure.to_config().background == "black"

    snapshot = hkw.observe(figure, views=["front"], passes=["beauty"]).snapshot(
        "front", "beauty"
    )
    assert snapshot.image.convert("RGB").getpixel((0, 0)) == (0, 0, 0)

    layer = hkw.layer(_triangle())
    config = hkw.config()
    config.background = "black"
    observation = hkw.observe(
        layer, views=["front"], passes=["beauty"], resolution=(96, 64), config=config
    )
    assert observation.snapshot("front", "beauty").image.convert("RGB").getpixel(
        (0, 0)
    ) == (0, 0, 0)

    transparent = Image.new("RGBA", (96, 64), (255, 255, 255, 0))
    raster = composite_overlays(transparent, [], [], figure.scene.output.background)
    assert raster.getpixel((0, 0)) == (0, 0, 0, 255)


def test_black_viewer_switches_to_light_background(playwright_browser, tmp_path):
    import io
    from PIL import Image
    from playwright.sync_api import sync_playwright

    figure = hkw.figure(hkw.layer(_triangle())).output(background="black")
    viewer = hkw.render(
        figure, backend="webgl", filename=tmp_path / "black.html", offline=True
    )
    with sync_playwright() as runtime:
        browser = runtime.chromium.launch(
            headless=True, args=["--allow-file-access-from-files"]
        )
        try:
            page = browser.new_page(viewport={"width": 1024, "height": 800})
            page.goto(viewer.path.resolve().as_uri(), wait_until="domcontentloaded")
            page.wait_for_function("window.__hakowan_loaded === true")
            with Image.open(io.BytesIO(page.screenshot())) as screenshot:
                assert screenshot.convert("RGB").getpixel((2, 2)) == (0, 0, 0)
            page.locator("#btn-bg").click()
            page.locator('[data-background="light"]').click()
            with Image.open(io.BytesIO(page.screenshot())) as screenshot:
                assert min(screenshot.convert("RGB").getpixel((2, 2))) > 100
        finally:
            browser.close()


@pytest.mark.parametrize("preset", [None, "studio"])
def test_clear_lights_and_disabled_environment(preset):
    figure = (
        hkw.figure(hkw.layer(_triangle()))
        .light("point")
        .clear_lights()
        .environment(enabled=False, preset=preset)
    )

    config = figure.to_config()

    assert figure.scene.lights == ()
    assert config.emitters == []
    assert not config.environment_visible


@pytest.mark.parametrize(
    "factory",
    [
        lambda: hkw.PerspectiveCamera(eye=(1.0, 2.0, 3.0)),
        lambda: hkw.OrthographicCamera(eye=(1.0, 2.0, 3.0)),
        lambda: hkw.ThinLensCamera(
            eye=(1.0, 2.0, 3.0), aperture_radius=0.2, focus_distance=4.0
        ),
    ],
)
def test_camera_variants_resolve_to_config(factory):
    figure = hkw.figure(hkw.layer(_triangle())).camera(factory())
    config = figure.to_config()
    assert tuple(config.sensor.location) == (1.0, 2.0, 3.0)


def test_scene_model_validation():
    with pytest.raises(ValueError, match="eye and target"):
        hkw.PerspectiveCamera(eye=(0, 0, 0), target=(0, 0, 0))
    with pytest.raises(ValueError, match="non-zero"):
        hkw.DirectionalLight(direction=(0, 0, 0))
    with pytest.raises(ValueError, match="parallel"):
        hkw.PerspectiveCamera(eye=(0, 0, 5), target=(0, 0, 0), up=(0, 0, 1))
    with pytest.raises(ValueError, match="positive"):
        hkw.OutputSettings(width=0)
    with pytest.raises(ValueError, match="duplicates"):
        hkw.OutputSettings(passes=("beauty", "beauty"))


def test_output_settings_preserve_raster_transparency_by_default():
    output = hkw.OutputSettings()
    figure = hkw.figure(hkw.layer(_triangle())).output(width=320, height=200)

    assert output.background is None
    assert figure.to_config().background is None


def test_figure_render_uses_scene_settings_and_explicit_config_wins(tmp_path):
    figure = (
        hkw.figure(hkw.layer(_triangle()))
        .camera("perspective", eye=(2.0, 3.0, 4.0))
        .output(width=320, height=200, background="light")
    )
    figure_path = tmp_path / "figure.html"
    hkw.render(figure, filename=figure_path, backend="webgl")
    figure_html = figure_path.read_text(encoding="utf-8")

    assert "const INITIAL_EYE    = [2.0, 3.0, 4.0]" in figure_html
    assert 'let bgMode = "light"' in figure_html

    config = hkw.config()
    config.sensor.location = [9.0, 8.0, 7.0]
    explicit_path = tmp_path / "explicit.html"
    hkw.render(figure, config=config, filename=explicit_path, backend="webgl")
    explicit_html = explicit_path.read_text(encoding="utf-8")

    assert "const INITIAL_EYE    = [9.0, 8.0, 7.0]" in explicit_html


def test_figure_output_passes_drive_render_manifest(tmp_path):
    figure = hkw.figure(hkw.layer(_triangle())).output(
        width=80, height=60, passes=("beauty", "depth", "normal")
    )
    result = hkw.render(figure, filename=tmp_path / "viewer.html", backend="webgl")

    assert result.outputs == {
        "main": tmp_path / "viewer.html",
        "depth": "interactive",
        "normal": "interactive",
    }


def test_webgl_emits_point_and_directional_lights(tmp_path):
    pygltflib = pytest.importorskip("pygltflib")
    figure = (
        hkw.figure(hkw.layer(_triangle()))
        .environment(enabled=False)
        .light("point", position=(1, 2, 3), color="red", intensity=4)
        .light("directional", direction=(0, 0, -1), color="blue", intensity=2)
    )
    output = tmp_path / "lights.html"

    hkw.render(figure, filename=output, backend="webgl")
    gltf = pygltflib.GLTF2().load_from_bytes(_glb_from_html(output))
    lights = gltf.extensions["KHR_lights_punctual"]["lights"]

    assert [light["type"] for light in lights] == ["point", "directional"]
    assert lights[0]["color"] == pytest.approx([1.0, 0.0, 0.0])
    assert lights[0]["intensity"] == pytest.approx(4.0)
    assert lights[1]["color"] == pytest.approx([0.0, 0.0, 1.0])
    assert lights[1]["intensity"] == pytest.approx(2.0)


@pytest.mark.parametrize(
    ("preset", "image_format"),
    [(None, "exr"), ("studio", "hdr"), ("white", "exr")],
)
def test_webgl_uses_visible_declarative_environment(tmp_path, preset, image_format):
    figure = hkw.figure(hkw.layer(_triangle())).environment(visible=True, preset=preset)
    output = tmp_path / "environment.html"

    hkw.render(figure, filename=output, backend="webgl")
    html = output.read_text(encoding="utf-8")

    assert '"background": true' in html
    assert f'"format": "{image_format}"' in html


def test_environment_defaults_preserve_inheritance_and_literal_paths():
    from hakowan.setup.emitter import Envmap

    figure = hkw.figure(hkw.layer(_triangle()))
    base = hkw.config()
    custom = figure.environment("museum").to_config().emitters[0]
    base.emitters = [custom]

    assert isinstance(custom, Envmap)
    assert custom.filename.as_posix() == "museum"
    assert figure.to_config(base).emitters[0] == custom

    default = figure.environment().to_config(base).emitters[0]
    explicit = figure.environment(preset="museum").to_config(base).emitters[0]
    assert isinstance(default, Envmap) and isinstance(explicit, Envmap)
    assert default.filename.is_file()
    assert default.filename.name == "museum.exr"
    assert explicit.filename == default.filename


def test_environment_rejects_unknown_presets_and_conflicting_sources():
    figure = hkw.figure(hkw.layer(_triangle()))

    with pytest.raises(
        ValueError, match="Invalid environment preset 'outdoors'.*museum, studio"
    ):
        figure.environment(preset="outdoors")
    with pytest.raises(ValueError, match="path and preset are mutually exclusive"):
        figure.environment("custom.exr", preset="museum")


def test_figure_schema_round_trips_environment_preset(tmp_path):
    from hakowan.setup.emitter import Envmap

    mesh = _triangle()
    settings = {"scale": 0.5, "rotation": 90.0, "up": (0, 0, 1), "visible": True}
    figure = hkw.figure(hkw.layer(mesh)).environment(preset="studio", **settings)

    spec = hkw.to_spec(figure, data_ids={id(mesh): "mesh"})
    payload = spec.to_dict()
    assert payload["scene"]["environment"]["preset"] == "studio"
    assert payload["scene"]["environment"]["path"] is None

    restored = hkw.from_spec(payload, data_resolver={"mesh": mesh}, base_dir=tmp_path)
    assert isinstance(restored, hkw.Figure)
    assert hkw.to_spec(restored, data_ids={id(mesh): "mesh"}).to_dict() == payload
    config = restored.to_config()
    emitter = config.emitters[0]
    assert isinstance(emitter, Envmap)
    assert emitter.filename.name == "studio.hdr" and emitter.filename.is_file()
    assert emitter.scale == 0.5 and emitter.rotation == 90.0
    assert tuple(emitter.up) == (0, 0, 1)
    assert config.environment_visible


def test_color_environment_round_trips_without_a_generated_path(tmp_path):
    mesh = _triangle()
    figure = hkw.figure(hkw.layer(mesh)).environment(
        preset=(0.5, 0.25, 1), scale=0.25, visible=True
    )
    data_ids = {id(mesh): "mesh"}

    payload = hkw.to_spec(figure, data_ids=data_ids).to_dict()
    environment = payload["scene"]["environment"]
    assert environment["path"] is None
    assert environment["preset"] == [0.5, 0.25, 1]
    assert "color" not in environment

    restored = hkw.from_spec(payload, data_resolver={"mesh": mesh}, base_dir=tmp_path)
    assert hkw.to_spec(restored, data_ids=data_ids).to_dict() == payload
    config = restored.to_config()
    assert config.emitters[0].filename.is_file()
    assert config.emitters[0].scale == 0.25
    assert config.environment_visible


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"preset": "color"}, "valid sRGB"),
        ({"preset": "#fff"}, "valid sRGB"),
        ({"preset": "#0000+f"}, "valid sRGB"),
        ({"preset": "##ffffff"}, "valid sRGB"),
        ({"preset": 10**400}, "valid sRGB"),
        ({"preset": (0, np.nan, 1)}, "channels must be"),
    ],
)
def test_color_environment_rejects_invalid_inputs(options, message):
    with pytest.raises(ValueError, match=message):
        hkw.figure(hkw.layer(_triangle())).environment(**options)


def _first_exr_pixel(path):
    """Read the first pixel of an uncompressed BGR-planar scanline EXR."""
    data = path.read_bytes()
    assert data[:4] == b"\x76\x2f\x31\x01"
    index = 8
    width = height = None
    while data[index] != 0:
        end = data.index(b"\x00", index)
        name = data[index:end]
        index = end + 1
        end = data.index(b"\x00", index)
        index = end + 1
        size = int.from_bytes(data[index : index + 4], "little")
        index += 4
        value = data[index : index + size]
        index += size
        if name == b"dataWindow":
            x_min, y_min, x_max, y_max = np.frombuffer(value, dtype="<i4")
            width = int(x_max - x_min + 1)
            height = int(y_max - y_min + 1)
    index += 1 + height * 8
    payload_size = int.from_bytes(data[index + 4 : index + 8], "little")
    planes = data[index + 8 : index + 8 + payload_size]
    blue, green, red = np.frombuffer(planes, dtype="<f4").reshape(3, width)
    return float(red[0]), float(green[0]), float(blue[0])


def test_color_environment_recreates_missing_exr(tmp_path, monkeypatch):
    from hakowan.common.color import srgb_to_linear

    monkeypatch.setenv("HAKOWAN_CACHE_DIR", str(tmp_path))
    figure = hkw.figure(hkw.layer(_triangle())).environment(preset="#ff1515")
    first = figure.to_config().emitters[0].filename
    assert first.suffix == ".exr"
    assert first.is_file()
    expected = tuple(srgb_to_linear(channel) for channel in (1.0, 21 / 255, 21 / 255))
    assert _first_exr_pixel(first) == pytest.approx(expected)

    first.unlink()
    second = figure.to_config().emitters[0].filename
    assert second == first
    assert second.is_file()
    assert _first_exr_pixel(second) == pytest.approx(expected)


def test_figure_schema_1_1_round_trip_and_relative_environment(tmp_path):
    mesh = _triangle()
    figure = (
        hkw.figure(hkw.layer(mesh))
        .camera("thin_lens", eye=(2, 3, 4), aperture_radius=0.2)
        .light("directional", direction=(0, 0, -1), color="white", intensity=3)
        .environment("studio.exr", visible=True)
        .output(width=320, height=200, background="black", passes=("beauty", "depth"))
    )

    spec = hkw.to_spec(figure, data_ids={id(mesh): "mesh"})
    restored = hkw.from_spec(spec, data_resolver={"mesh": mesh}, base_dir=tmp_path)
    round_trip = hkw.to_spec(restored, data_ids={id(mesh): "mesh"})

    assert spec.version == "1.1"
    assert "preset" not in spec.to_dict()["scene"]["environment"]
    assert spec.scene.camera.kind == "thin_lens"
    assert isinstance(restored, hkw.Figure)
    assert restored.scene.environment.path == tmp_path / "studio.exr"
    assert spec.scene.output.background == "black"
    assert round_trip.to_json(canonical=True) == spec.to_json(canonical=True)


@pytest.mark.skipif(
    sys.platform == "win32" and os.environ.get("CI") == "true",
    reason="Mitsuba/Dr.Jit crashes during Python shutdown on Windows CI",
)
def test_mitsuba_directional_light_translation():
    pytest.importorskip("mitsuba")
    from hakowan.backends.mitsuba.emitter import generate_emitter_config
    from hakowan.setup.emitter import Directional

    config = generate_emitter_config(
        Directional(direction=[0, 0, -1], color="red", intensity=3.0)
    )

    assert config["type"] == "directional"
    assert config["direction"] == [0, 0, -1]
    assert config["irradiance"]["type"] == "rgb"


def test_schema_1_0_remains_backward_compatible():
    payload = {
        "$schema": "https://hakowan.github.io/hakowan/schema/v1.json",
        "version": "1.0",
        "root": {"kind": "layer", "spec": {}},
    }

    restored = hkw.from_spec(payload)

    assert isinstance(restored, hkw.layer)


def test_scene_validation_reports_backend_degradation(tmp_path):
    figure = (
        hkw.figure(hkw.layer(_triangle()))
        .camera("thin_lens")
        .output(passes=("beauty", "facet_id"))
    )
    strict = hkw.validate(figure, backend="webgl", strict=True)
    permissive = hkw.validate(figure, backend="webgl", strict=False)

    assert {item.code for item in strict.errors} >= {
        "backend.camera.thin_lens",
        "backend.passes.unsupported",
    }
    assert permissive.valid

    missing_environment = figure.environment(tmp_path / "missing.exr")
    report = hkw.validate(missing_environment, backend="webgl")
    assert any(item.code == "environment.path.missing" for item in report.errors)


def test_explicit_observation_options_override_figure(playwright_browser):
    figure = (
        hkw.figure(hkw.layer(_triangle()))
        .camera("perspective", eye=(0.0, 0.0, 4.0))
        .output(width=100, height=80, background="light")
    )
    explicit = hkw.CameraState(
        eye=(4.0, 0.0, 0.0),
        target=(0.0, 0.0, 0.0),
        up=(0.0, 1.0, 0.0),
    )

    snapshot = hkw.observe(
        figure,
        views=["right"],
        passes=["beauty"],
        cameras={"right": explicit},
        resolution=(32, 24),
        background="dark",
    ).snapshot("right", "beauty")

    assert snapshot.view == "right"
    assert snapshot.camera == explicit
    assert snapshot.image.size == (32, 24)
