from types import SimpleNamespace
import logging
import sys
from pathlib import Path

import lagrange
import numpy as np
import pytest

import hakowan.__main__ as cli


@pytest.mark.parametrize(
    ("installed", "expected"),
    [
        (["webgl", "blender", "mitsuba"], "mitsuba"),
        (["webgl", "blender"], "blender"),
    ],
)
def test_render_selects_first_available_native_backend(
    monkeypatch, installed, expected
):
    monkeypatch.setattr(cli.hkw, "list_backends", lambda: installed)

    args = cli.parse_args(["render", "mesh.obj"])

    assert args.action == "render"
    assert args.backend == expected
    assert args.input_mesh == ["mesh.obj"]


def test_outdated_mitsuba_is_skipped_and_explicit_selection_explains_upgrade(
    monkeypatch, triangle
):
    from hakowan import backends

    monkeypatch.setattr(backends.metadata, "version", lambda _: "3.9.0")
    monkeypatch.setattr(backends.importlib.util, "find_spec", lambda _: object())
    # Another test may already have loaded Mitsuba in this process.
    monkeypatch.delitem(backends._backends, "mitsuba", raising=False)

    assert "mitsuba" not in cli.hkw.list_backends()
    assert cli.parse_args(["render", "mesh.obj"]).backend == "blender"
    message = r"requires Mitsuba ~=3\.10; found 3\.9\.0.*pip install -U"
    with pytest.raises(SystemExit, match=message):
        cli.parse_args(["render", "mesh.obj", "--backend", "mitsuba"])
    with pytest.raises(ValueError, match=message):
        cli.hkw.render(cli.hkw.layer(triangle), backend="mitsuba")


def test_render_lighting_option_defaults_and_validation(monkeypatch, capsys):
    monkeypatch.setattr(cli.hkw, "list_backends", lambda: ["mitsuba"])
    assert cli.parse_args(["render", "mesh.obj"]).lighting == "museum"
    assert (
        cli.parse_args(["render", "mesh.obj", "--lighting", "studio"]).lighting
        == "studio"
    )
    with pytest.raises(SystemExit) as exc_info:
        cli.parse_args(["render", "mesh.obj", "--lighting", "invalid"])
    assert exc_info.value.code == 2
    assert "--lighting" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        cli.parse_args(["view", "mesh.obj", "--lighting", "studio"])


@pytest.mark.parametrize("lighting", ["museum", "studio"])
@pytest.mark.parametrize("turn_table", [0, 2])
def test_render_lighting_is_used_for_stills_and_turntables(
    monkeypatch, tmp_path, lighting, turn_table
):
    from PIL import Image

    monkeypatch.setattr(cli.hkw, "list_backends", lambda: ["mitsuba"])
    monkeypatch.setattr(
        cli.lagrange.io,
        "load_mesh",
        lambda *args, **kwargs: SimpleNamespace(num_facets=1),
    )
    monkeypatch.setattr(cli, "build_layer", lambda *args, **kwargs: object())
    monkeypatch.setattr(cli.hkw, "grid", lambda *args, **kwargs: object())
    maps = []

    def fake_render(layer, config, *, filename, **kwargs):
        emitter = config.emitters[0]
        path = Path(emitter.filename)
        assert path.exists()
        assert tuple(emitter.up) == (0, 0, 1)
        maps.append(path)
        Image.new("RGB", (2, 2), "white").save(filename)

    monkeypatch.setattr(cli.hkw, "render", fake_render)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "hkw",
            "render",
            "mesh.obj",
            "--lighting",
            lighting,
            "--z-up",
            "--turn-table",
            str(turn_table),
            "-o",
            str(tmp_path / "out.png"),
        ],
    )
    cli.main()
    assert len(maps) == (turn_table or 1)
    assert len(set(maps)) == 1
    if lighting == "studio":
        assert maps[0].name == "studio.hdr"
        assert not maps[0].exists()
    else:
        assert maps[0].name == "museum.exr"
        assert maps[0].exists()


@pytest.mark.parametrize(
    ("backend", "scene_parameter", "scene_suffix"),
    [("blender", "blend_file", ".blend"), ("mitsuba", "yaml_file", ".yaml")],
)
@pytest.mark.parametrize(
    "failure", [None, "before_save", "before_save_with_old_scene", "after_save"]
)
def test_serialized_studio_map_follows_saved_scene(
    monkeypatch, tmp_path, backend, scene_parameter, scene_suffix, failure
):
    monkeypatch.setattr(cli.hkw, "list_backends", lambda: ["blender", "mitsuba"])
    mesh = tmp_path / "mesh.obj"
    mesh.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")
    output = tmp_path / "out.png"
    scene = output.with_suffix(scene_suffix)
    hdr = tmp_path / "out.studio.hdr"
    if failure == "before_save_with_old_scene":
        scene.write_text("older scene")

    def render(layer, config, *, filename, backend, **serialization):
        assert filename == output
        assert serialization == {scene_parameter: scene}
        envmap = Path(config.emitters[0].filename)
        assert envmap == hdr and envmap.is_file()
        if failure in {"before_save", "before_save_with_old_scene"}:
            raise RuntimeError("failed before scene save")
        scene.write_text(str(envmap))
        if failure == "after_save":
            raise RuntimeError("failed after scene save")

    monkeypatch.setattr(cli.hkw, "render", render)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "hkw",
            "render",
            str(mesh),
            "--backend",
            backend,
            "--lighting",
            "studio",
            "--serialize",
            "-o",
            str(output),
        ],
    )
    if failure is None:
        cli.main()
    elif failure == "after_save":
        with pytest.raises(RuntimeError, match="failed after scene save"):
            cli.main()
    else:
        with pytest.raises(RuntimeError, match="failed before scene save"):
            cli.main()
        assert not hdr.exists()
        if failure == "before_save_with_old_scene":
            assert scene.read_text() == "older scene"
        else:
            assert not scene.exists()
        failure = None
        cli.main()  # The same output name is usable after a failure before save.

    assert scene.read_text() == str(hdr)
    original = hdr.read_bytes()
    with pytest.raises(SystemExit, match="Studio environment already exists"):
        cli.main()
    assert hdr.read_bytes() == original


def test_render_requires_mitsuba_or_blender(monkeypatch):
    monkeypatch.setattr(cli.hkw, "list_backends", lambda: ["webgl"])
    monkeypatch.setattr(sys, "argv", ["hkw", "render", "mesh.obj"])

    with pytest.raises(SystemExit, match="requires Mitsuba or Blender"):
        cli.main()


@pytest.mark.parametrize("backend_option", [[], ["--backend", "blender"]])
def test_render_selects_blender_for_facet_id(monkeypatch, backend_option):
    monkeypatch.setattr(
        cli.hkw, "list_backends", lambda: ["mitsuba", "webgl", "blender"]
    )

    args = cli.parse_args(["render", "mesh.obj", "--facet-id", *backend_option])

    assert args.backend == "blender"


def test_render_facet_id_requires_blender(monkeypatch):
    monkeypatch.setattr(cli.hkw, "list_backends", lambda: ["mitsuba", "webgl"])

    with pytest.raises(SystemExit, match="requires the Blender backend"):
        cli.parse_args(["render", "mesh.obj", "--facet-id"])


@pytest.mark.parametrize("backend", ["mitsuba", "blender"])
def test_render_selects_requested_backend(monkeypatch, backend):
    monkeypatch.setattr(cli.hkw, "list_backends", lambda: ["mitsuba", "blender"])

    args = cli.parse_args(["render", "mesh.obj", "--backend", backend])

    assert args.backend == backend


def test_render_does_not_fall_back_when_requested_backend_is_missing(monkeypatch):
    monkeypatch.setattr(cli.hkw, "list_backends", lambda: ["mitsuba"])

    with pytest.raises(SystemExit, match=r"Install 'hakowan\[blender\]'"):
        cli.parse_args(["render", "mesh.obj", "--backend", "blender"])


def test_render_rejects_facet_id_with_explicit_mitsuba(monkeypatch, capsys):
    monkeypatch.setattr(cli.hkw, "list_backends", lambda: ["mitsuba", "blender"])

    with pytest.raises(SystemExit) as error:
        cli.parse_args(["render", "mesh.obj", "--backend", "mitsuba", "--facet-id"])

    assert error.value.code == 2
    assert "--facet-id requires the Blender backend" in capsys.readouterr().err


@pytest.mark.parametrize("value", ["0", "-1", "1.5", "many"])
def test_render_rejects_invalid_sample_counts(capsys, value):
    with pytest.raises(SystemExit) as error:
        cli.parse_args(["render", "mesh.obj", "--samples", value])

    assert error.value.code == 2
    assert "samples must be a positive integer" in capsys.readouterr().err


@pytest.mark.parametrize(
    "option", [["--samples", "2"], ["--backend", "blender"], ["--serialize"]]
)
def test_view_rejects_native_render_options(capsys, option):
    with pytest.raises(SystemExit) as error:
        cli.parse_args(["view", "mesh.obj", *option])

    assert error.value.code == 2
    assert f"unrecognized arguments: {option[0]}" in capsys.readouterr().err


def test_turntable_rejects_scene_serialization(capsys):
    with pytest.raises(SystemExit) as error:
        cli.parse_args(["render", "mesh.obj", "--turn-table", "2", "--serialize"])

    assert error.value.code == 2
    assert "--serialize is only supported for still renders" in capsys.readouterr().err


@pytest.mark.parametrize("turn_table", [0, 2])
@pytest.mark.parametrize("samples", [None, 512])
def test_render_uses_sample_count_for_each_image(
    monkeypatch, tmp_path, triangle, turn_table, samples
):
    from PIL import Image

    mesh = tmp_path / "mesh.ply"
    lagrange.io.save_mesh(mesh, triangle)
    output = tmp_path / "out.png"
    observed = []

    def render(layer, config, *, filename, backend):
        observed.append(config.sampler.sample_count)
        Image.new("RGB", (2, 2)).save(filename)

    monkeypatch.setattr(cli.hkw, "list_backends", lambda: ["mitsuba"])
    monkeypatch.setattr(cli.hkw, "render", render)
    argv = [
        "hkw",
        "render",
        str(mesh),
        "-o",
        str(output),
        "--turn-table",
        str(turn_table),
    ]
    if samples is not None:
        argv.extend(["--samples", str(samples)])
    monkeypatch.setattr(sys, "argv", argv)

    cli.main()

    assert observed == [samples if samples is not None else 256] * (turn_table or 1)


@pytest.mark.parametrize(
    ("backend", "parameter", "suffix"),
    [("blender", "blend_file", ".blend"), ("mitsuba", "yaml_file", ".yaml")],
)
def test_still_serializes_only_the_selected_backend(
    monkeypatch, tmp_path, triangle, backend, parameter, suffix
):
    mesh = tmp_path / "mesh.ply"
    lagrange.io.save_mesh(mesh, triangle)
    output = tmp_path / "out.png"
    exports = []

    def render(layer, config, *, filename, backend, **kwargs):
        exports.append((backend, kwargs))

    monkeypatch.setattr(cli.hkw, "list_backends", lambda: ["mitsuba", "blender"])
    monkeypatch.setattr(cli.hkw, "render", render)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "hkw",
            "render",
            str(mesh),
            "-o",
            str(output),
            "--backend",
            backend,
            "--serialize",
        ],
    )

    cli.main()

    assert exports == [(backend, {parameter: output.with_suffix(suffix)})]


def test_view_rejects_facet_id():
    with pytest.raises(SystemExit, match="only available with hkw render"):
        cli.parse_args(["view", "mesh.obj", "--facet-id"])


def test_view_always_selects_webgl(monkeypatch):
    monkeypatch.setattr(cli.hkw, "list_backends", lambda: ["mitsuba"])

    args = cli.parse_args(["view", "mesh.obj"])

    assert args.action == "view"
    assert args.backend == "webgl"
    assert args.input_mesh == ["mesh.obj"]


@pytest.mark.parametrize("action", ["view", "render"])
def test_turn_table_rejects_negative_counts(monkeypatch, capsys, action):
    monkeypatch.setattr(cli.hkw, "list_backends", lambda: ["mitsuba", "webgl"])

    with pytest.raises(SystemExit) as error:
        cli.parse_args([action, "mesh.obj", "--turn-table", "-1"])

    assert error.value.code == 2
    assert "--turn-table" in capsys.readouterr().err


@pytest.mark.parametrize("count", [0, 1, 12])
def test_turn_table_accepts_nonnegative_counts(count):
    args = cli.parse_args(["view", "mesh.obj", "--turn-table", str(count)])

    assert args.turn_table == count


def test_clip_accepts_negative_axis_with_equals_form():
    args = cli.parse_args(["view", "mesh.obj", "--clip=-y:0.3"])

    assert args.clip == ("-y", 0.3)


@pytest.mark.parametrize(
    ("facet_counts", "expected_point_cloud"),
    [([0], True), ([0, 0], True), ([0, 1], False)],
)
def test_main_enables_point_mode_only_for_facet_free_inputs(
    monkeypatch, tmp_path, facet_counts, expected_point_cloud
):
    paths = [tmp_path / f"input-{index}.ply" for index in range(len(facet_counts))]
    loaded_paths = []
    point_cloud_modes = []

    def load_mesh(path, *, quiet, stitch_vertices):
        loaded_paths.append(path)
        return SimpleNamespace(num_facets=facet_counts[len(loaded_paths) - 1])

    def build_layer(args, mesh_path, *, normalize, mesh):
        point_cloud_modes.append(args.point_cloud)
        return object()

    monkeypatch.setattr(cli.lagrange.io, "load_mesh", load_mesh)
    monkeypatch.setattr(cli, "build_layer", build_layer)
    monkeypatch.setattr(cli.hkw, "grid", lambda layers, **kwargs: object())
    monkeypatch.setattr(cli.hkw, "render", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        sys,
        "argv",
        ["hkw", "view", *(str(path) for path in paths), "--no-open"],
    )

    cli.main()

    assert loaded_paths == [str(path) for path in paths]
    assert point_cloud_modes == [expected_point_cloud] * len(paths)


def test_point_size_uses_screen_pixels(triangle):
    args = cli.parse_args(
        ["view", "unused.ply", "--point-cloud", "--point-size", "3.5"]
    )

    layer = cli.build_layer(args, "unused.ply", mesh=triangle)
    size = next(
        channel
        for channel in layer._spec.channels
        if isinstance(channel, cli.hkw.channel.Size)
    )

    assert size.data == 3.5
    assert size.space == "screen"


@pytest.mark.parametrize(
    ("preset", "material_type"),
    [
        ("glass", cli.hkw.material.ThinDielectric),
        ("thinglass", cli.hkw.material.ThinDielectric),
        ("solidglass", cli.hkw.material.Dielectric),
        ("roughglass", cli.hkw.material.RoughDielectric),
    ],
)
@pytest.mark.parametrize("tint", [None, "#3366ff"], ids=["clear", "tinted"])
def test_glass_material_presets(triangle, preset, material_type, tint):
    argv = ["view", "unused.ply", "--material", preset]
    if tint is not None:
        argv.extend(["--color", tint])
    layer = cli.build_layer(cli.parse_args(argv), "unused.ply", mesh=triangle)
    material = cli.hkw.compile(layer)[0].material_channel

    assert type(material) is material_type
    assert material.color == ("white" if tint is None else tint)
    assert material.specular_reflectance == pytest.approx(0.5)


@pytest.mark.parametrize("preset", ["glass", "thinglass", "solidglass", "roughglass"])
@pytest.mark.parametrize("action", ["view", "render"])
def test_cli_rejects_glass_back_color(action, preset, capsys):
    with pytest.raises(SystemExit) as exc_info:
        cli.parse_args(
            [action, "mesh.obj", "--material", preset, "--back-color", "red"]
        )
    assert exc_info.value.code == 2
    error = capsys.readouterr().err
    assert "--back-color is not supported with glass presets" in error


def test_invalid_material_reports_presets(triangle):
    args = cli.parse_args(["view", "unused.ply", "--material", "not_a_material"])
    with pytest.raises(SystemExit, match="not a material preset") as exc_info:
        cli.build_layer(args, "unused.ply", mesh=triangle)
    assert "glass, thinglass, solidglass, roughglass" in str(exc_info.value)


@pytest.mark.parametrize("argv", [[], ["mesh.obj"], ["compile", "mesh.obj"]])
def test_action_is_required_and_limited(argv):
    with pytest.raises(SystemExit):
        cli.parse_args(argv)


@pytest.mark.parametrize(
    ("mesh_count", "expected_columns"),
    [(1, 1), (2, 2), (3, 3), (4, 2), (5, 3), (6, 3)],
)
def test_main_grid_columns(monkeypatch, tmp_path, mesh_count, expected_columns):
    paths = [tmp_path / f"input-{i}.ply" for i in range(mesh_count)]
    captured_grid_kwargs = {}

    monkeypatch.setattr(
        cli.lagrange.io,
        "load_mesh",
        lambda path, *, quiet, stitch_vertices: SimpleNamespace(num_facets=1),
    )
    monkeypatch.setattr(
        cli, "build_layer", lambda args, path, *, normalize, mesh: cli.hkw.layer()
    )

    def fake_grid(layers, **kwargs):
        captured_grid_kwargs.update(kwargs)
        return cli.hkw.layer()

    monkeypatch.setattr(cli.hkw, "grid", fake_grid)
    monkeypatch.setattr(cli.hkw, "render", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        sys,
        "argv",
        ["hkw", "view", *(str(path) for path in paths), "--no-open"],
    )

    cli.main()

    assert captured_grid_kwargs["columns"] == expected_columns


def test_clip_with_seams_extracts_curve_from_clipped_surface():
    mesh = lagrange.SurfaceMesh()
    mesh.add_vertices(
        np.array(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
            ]
        )
    )
    mesh.add_triangle(0, 1, 2)
    mesh.add_triangle(0, 2, 3)
    mesh.create_attribute(
        "uv",
        element=lagrange.AttributeElement.Indexed,
        usage=lagrange.AttributeUsage.UV,
        initial_values=np.array(
            [
                [0.0, 0.0],
                [1.0, 0.0],
                [1.0, 1.0],
                [0.1, 0.1],
                [1.1, 1.1],
                [0.0, 1.0],
            ]
        ),
        initial_indices=np.array([0, 1, 2, 3, 4, 5], dtype=np.uint32),
    )
    args = cli.parse_args(["view", "unused.mesh", "--clip", "x", "--seams"])

    layer = cli.build_layer(args, "unused.mesh", mesh=mesh)
    scene = cli.hkw.compiler.compile(layer)

    surface_mesh = next(
        view.data_frame.mesh for view in scene if view.mark == cli.hkw.mark.Surface
    )
    curve_mesh = next(
        view.data_frame.mesh for view in scene if view.mark == cli.hkw.mark.Curve
    )
    assert np.all(surface_mesh.vertices[:, 0] >= 0.5 - 1e-9)
    assert curve_mesh.num_facets > 0
    assert np.all(curve_mesh.vertices[:, 0] >= 0.5 - 1e-9)
    assert any(
        {
            tuple(np.round(curve_mesh.vertices[index, :2], 6))
            for index in curve_mesh.get_facet_vertices(facet)
        }
        == {(0.5, 0.5), (1.0, 1.0)}
        for facet in range(curve_mesh.num_facets)
    )
    assert mesh.is_attribute_indexed("uv")


@pytest.mark.parametrize("field_style", ["streamline", "arrow", "fur"])
def test_clip_with_vector_field_clips_before_overlay_generation(field_style):
    mesh = lagrange.SurfaceMesh()
    mesh.add_vertices(
        np.array(
            [[0.0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]],
            dtype=np.float64,
        )
    )
    mesh.add_triangles(np.array([[0, 1, 2], [0, 2, 3]], dtype=np.uint32))
    mesh.create_attribute(
        "flow",
        element=lagrange.AttributeElement.Facet,
        usage=lagrange.AttributeUsage.Vector,
        initial_values=np.array([[0, 1, 0], [0, 1, 0]], dtype=np.float64),
    )
    args = cli.parse_args(
        [
            "render",
            "--vector-field",
            "flow",
            "--field-style",
            field_style,
            "--num-streamlines",
            "4",
            "--clip",
            "x",
            "unused.mesh",
        ]
    )

    scene = cli.hkw.compiler.compile(cli.build_layer(args, "unused.mesh", mesh=mesh))
    curve = next(view for view in scene if view.mark == cli.hkw.mark.Curve)

    assert curve.data_frame.mesh.num_facets > 0
    assert np.all(curve.data_frame.mesh.vertices[:, 0] >= 0.5 - 1e-9)


def test_singularity_adds_valence_point_view():
    mesh = lagrange.SurfaceMesh()
    mesh.add_vertices(
        np.array(
            [[1.0, 1.0, 1.0], [-1.0, -1.0, 1.0], [-1.0, 1.0, -1.0], [1.0, -1.0, -1.0]]
        )
    )
    mesh.add_triangles(
        np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]], dtype=np.uint32)
    )
    args = cli.parse_args(["view", "unused.mesh", "--singularity", "--no-open"])

    scene = cli.hkw.compiler.compile(cli.build_layer(args, "unused.mesh", mesh=mesh))

    point_views = [view for view in scene if view.mark == cli.hkw.mark.Point]
    assert len(point_views) == 1
    assert point_views[0].data_frame is not None
    assert point_views[0].data_frame.mesh.num_vertices == 4


def test_view_preserves_accessible_temporary_html_if_browser_open_fails(
    monkeypatch, tmp_path, triangle, caplog
):
    from urllib.parse import urlsplit
    from urllib.request import url2pathname

    mesh_path = tmp_path / "mesh.ply"
    lagrange.io.save_mesh(mesh_path, triangle)
    attempted_urls = []

    def failed_open(url):
        attempted_urls.append(url)
        return False

    monkeypatch.setattr(cli.webbrowser, "open", failed_open)
    monkeypatch.setattr(sys, "argv", ["hkw", "view", str(mesh_path)])
    caplog.set_level(logging.WARNING, logger="hakowan")

    cli.main()

    saved_path = Path(url2pathname(urlsplit(attempted_urls[0]).path))
    try:
        warnings = [
            record for record in caplog.records if record.levelno == logging.WARNING
        ]
        reported_path = Path(warnings[-1].args[0])
        assert saved_path.is_file()
        assert reported_path.samefile(saved_path)
        assert not mesh_path.with_suffix(".html").exists()
    finally:
        saved_path.unlink(missing_ok=True)


@pytest.mark.parametrize("suffix", [".png", ".jpg"])
def test_khr_texture_conversion_preserves_external_source(tmp_path, suffix):
    from PIL import Image
    from hakowan.cli.materials import extract_material

    source = tmp_path / f"source{suffix}"
    Image.new("RGB", (2, 2), "red").save(source)
    original = source.read_bytes()
    decoded = np.full((2, 2, 3), 128, dtype=np.uint8)
    scene = lagrange.scene.Scene()
    material = lagrange.scene.Material()
    material.extensions.data = {
        "KHR_materials_pbrSpecularGlossiness": {"diffuseTexture": {"index": 0}}
    }
    image = lagrange.scene.Image()
    image.uri = str(source)
    image.image.data = decoded
    texture = lagrange.scene.Texture()
    texture.image = 0
    scene.materials.append(material)
    scene.images.append(image)
    scene.textures.append(texture)

    converted = extract_material(scene)[0].color.filename
    try:
        assert source.read_bytes() == original
        assert converted != source
        with Image.open(converted) as result:
            assert result.format == "PNG"
            np.testing.assert_array_equal(np.asarray(result)[..., :3], decoded)
            np.testing.assert_array_equal(np.asarray(result)[..., 3], 255)
    finally:
        if converted != source:
            converted.unlink(missing_ok=True)


def test_khr_texture_conversion_rejects_empty_image():
    from hakowan.cli.materials import extract_material

    scene = lagrange.scene.Scene()
    material = lagrange.scene.Material()
    material.extensions.data = {
        "KHR_materials_pbrSpecularGlossiness": {"diffuseTexture": {"index": 0}}
    }
    image = lagrange.scene.Image()
    image.image.data = np.empty((0, 2, 3), dtype=np.uint8)
    texture = lagrange.scene.Texture()
    texture.image = 0
    scene.materials.append(material)
    scene.images.append(image)
    scene.textures.append(texture)

    with pytest.raises(ValueError, match="KHR texture image data is empty"):
        extract_material(scene)
