from __future__ import annotations

import json
from dataclasses import replace

import lagrange
import numpy as np
import pytest
from PIL import Image

import hakowan as hkw
from hakowan.common.overlay import (
    _offset_label_origin,
    _place_world_label,
    composite_overlay_file,
    composite_overlays,
    _project_world_annotations,
)
from hakowan.common.colormap.named_colormaps import get_colormap
from hakowan.compiler.overlay import (
    CompiledAnnotation,
    CompiledLegend,
    CompiledWorldAnnotation,
)
from hakowan.setup.sensor import Orthographic, Perspective


def _scalar_mesh():
    mesh = lagrange.SurfaceMesh()
    mesh.add_vertices(np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]))
    mesh.add_triangle(0, 1, 2)
    mesh.create_attribute(
        "temperature",
        element=lagrange.AttributeElement.Vertex,
        usage=lagrange.AttributeUsage.Scalar,
        initial_values=np.array([10.0, 20.0, 30.0]),
    )
    return mesh


@pytest.fixture(scope="module")
def playwright_browser():
    playwright = pytest.importorskip("playwright.sync_api")
    try:
        with playwright.sync_playwright() as runtime:
            browser = runtime.chromium.launch(headless=True)
            browser.close()
    except playwright.Error as exc:
        pytest.skip(f"Playwright Chromium is unavailable: {exc}")


def test_compile_collects_continuous_legend_and_annotation():
    mesh = _scalar_mesh()
    layer = (
        hkw.layer(mesh)
        .material(
            "Diffuse",
            hkw.texture.ScalarField(
                hkw.attribute("temperature", unit="°C"),
                colormap="viridis",
                legend=hkw.Legend(title="Temperature", ticks=3, format=".1f"),
            ),
        )
        .annotate(
            "heated surface",
            position=(0.5, 0.05),
            anchor="center",
            background="black",
        )
    )

    scene = hkw.compile(layer)

    assert len(scene.legends) == 1
    legend = scene.legends[0]
    assert legend.title == "Temperature"
    assert legend.units == "°C"
    assert legend.domain == (10.0, 30.0)
    assert legend.values == (10.0, 20.0, 30.0)
    assert legend.labels == ("10.0", "20.0", "30.0")
    assert len(legend.colors) == 16
    assert len(scene.annotations) == 1
    assert scene.annotations[0].text == "heated surface"


def test_legend_domain_tracks_user_scale_pipeline():
    mesh = _scalar_mesh()
    field = hkw.attribute("temperature", unit="K", scale=hkw.scale.Uniform(factor=2.0))

    scene = hkw.compile(
        hkw.layer(mesh).material("Diffuse", hkw.texture.ScalarField(field))
    )

    assert scene.legends[0].domain == (20.0, 60.0)
    assert scene.legends[0].scale == ("uniform",)


def test_legend_domain_uses_declared_normalize_output_range():
    mesh = _scalar_mesh()
    field = hkw.attribute(
        "temperature",
        scale=hkw.scale.Normalize(
            domain_min=0.0,
            domain_max=100.0,
            range_min=0.0,
            range_max=1.0,
        ),
    )

    scene = hkw.compile(
        hkw.layer(mesh).material("Diffuse", hkw.texture.ScalarField(field))
    )

    assert scene.legends[0].domain == (0.0, 1.0)
    assert scene.legends[0].values == (0.0, 0.25, 0.5, 0.75, 1.0)


def test_normalize_domain_controls_colormap_coordinates():
    mesh = _scalar_mesh()
    colormap = get_colormap("viridis")
    assert colormap is not None

    def compile_colors(domain_max):
        field = hkw.attribute(
            "temperature",
            scale=hkw.scale.Normalize(
                domain_min=0.0,
                domain_max=domain_max,
                range_min=0.0,
                range_max=1.0,
            ),
        )
        view = hkw.compile(
            hkw.layer(mesh).material("Diffuse", hkw.texture.ScalarField(field))
        )[0]
        color_id = view.data_frame.mesh.get_matching_attribute_id(
            usage=lagrange.AttributeUsage.Color
        )
        return np.asarray(view.data_frame.mesh.attribute(color_id).data).copy()

    wide = compile_colors(100.0)
    narrow = compile_colors(30.0)

    np.testing.assert_allclose(wide[0], colormap(0.1).data)
    np.testing.assert_allclose(narrow[0], colormap(1.0 / 3.0).data)
    assert not np.allclose(wide, narrow)


def test_legend_colors_follow_requested_colormap_range():
    mesh = _scalar_mesh()
    scene = hkw.compile(
        hkw.layer(mesh).material(
            "Diffuse",
            hkw.texture.ScalarField(
                "temperature", colormap="viridis", range=(0.25, 0.75)
            ),
        )
    )
    colormap = get_colormap("viridis")
    assert colormap is not None
    np.testing.assert_allclose(scene.legends[0].colors[0], colormap(0.25).data[:3])
    np.testing.assert_allclose(scene.legends[0].colors[-1], colormap(0.75).data[:3])


def test_unsupported_data_driven_hair_color_has_no_legend():
    scene = hkw.compile(
        hkw.layer(_scalar_mesh()).material(
            "Hair", color=hkw.texture.ScalarField("temperature")
        )
    )

    assert scene.legends == []


def test_compile_collects_categorical_labels_and_deduplicates_overlay():
    mesh = _scalar_mesh()
    legend = hkw.Legend(category_labels={"10": "cold", "20": "compact", "20.0": "warm"})
    base = (
        hkw.layer(mesh)
        .material(
            "Diffuse",
            hkw.texture.ScalarField(
                "temperature", colormap="set1", categories=True, legend=legend
            ),
        )
        .annotate("same")
    )

    scene = hkw.compile(base + base)

    assert len(scene.legends) == 1
    assert scene.legends[0].categories
    assert scene.legends[0].values == (10.0, 20.0, 30.0)
    assert scene.legends[0].labels == ("cold", "warm", "30")
    assert len(scene.legends[0].colors) == 3
    assert len(scene.annotations) == 1


@pytest.mark.parametrize(
    "texture",
    [
        hkw.texture.ScalarField("temperature", legend=False),
        hkw.texture.ScalarField("temperature", colormap="identity"),
    ],
)
def test_legend_can_be_suppressed(texture):
    scene = hkw.compile(hkw.layer(_scalar_mesh()).material("Diffuse", texture))
    assert scene.legends == []


def test_annotation_validation_and_shorthand():
    mesh = _scalar_mesh()
    layer = hkw.layer(mesh).annotate(
        "center", position=(0.5, 0.5), anchor="center", color="red"
    )

    assert layer._spec.annotations == [
        hkw.Annotation("center", position=(0.5, 0.5), anchor="center", color="red")
    ]
    with pytest.raises(ValueError, match="position"):
        hkw.Annotation("outside", position=(2.0, 0.0))
    with pytest.raises(ValueError, match="exactly two"):
        hkw.Annotation("short", position=(0.5,))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="exactly two"):
        hkw.Annotation("long", position=(0.2, 0.3, 0.4))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="ticks"):
        hkw.Legend(ticks=1)


def test_raster_overlay_compositor_adds_panel_and_annotation(tmp_path):
    legend = CompiledLegend(
        title="Temperature",
        units="°C",
        categories=False,
        domain=(0.0, 1.0),
        values=(0.0, 0.5, 1.0),
        labels=("0", "0.5", "1"),
        colors=((0.0, 0.0, 1.0), (1.0, 0.0, 0.0)),
        position="right",
        width=120,
        scale=("normalize",),
    )
    annotation = CompiledAnnotation(
        text="sample",
        position=(0.5, 0.1),
        color=(1.0, 1.0, 1.0),
        font_size=14,
        anchor="center",
        background=(0.0, 0.0, 0.0),
        padding=3,
    )
    source = Image.new("RGB", (200, 80), "navy")

    result = composite_overlays(source, [legend], [annotation])

    assert result.size == (200, 80)
    assert np.asarray(result)[:, 80:].std() > 0
    path = tmp_path / "overlay.png"
    source.save(path)
    assert composite_overlay_file(path, [legend], [annotation])
    with Image.open(path) as encoded:
        assert encoded.size == (200, 80)
    pcx_path = tmp_path / "overlay.pcx"
    source.save(pcx_path)
    assert composite_overlay_file(pcx_path, [legend], [annotation])
    with Image.open(pcx_path) as encoded:
        assert encoded.mode == "RGB"
        assert encoded.size == (200, 80)
    assert not composite_overlay_file(tmp_path / "image.exr", [legend], [])


@pytest.mark.parametrize(("position", "source_x"), [("left", 120), ("right", 0)])
def test_raster_legend_expands_narrow_image(position, source_x):
    legend = CompiledLegend(
        title="Value",
        units=None,
        categories=False,
        domain=(0.0, 1.0),
        values=(0.0, 0.5, 1.0),
        labels=("0", "0.5", "1"),
        colors=((0.0, 0.0, 1.0), (1.0, 0.0, 0.0)),
        position=position,
        width=120,
        scale=(),
    )
    source = Image.new("RGBA", (64, 160), (0, 0, 0, 0))

    result = composite_overlays(source, [legend], [])

    assert result.size == (184, 160)
    embedded = result.crop((source_x, 0, source_x + source.width, source.height))
    assert np.array_equal(np.asarray(embedded), np.asarray(source))
    panel_x = 0 if position == "left" else source.width
    panel = np.asarray(result.crop((panel_x, 0, panel_x + legend.width, source.height)))
    assert np.any(panel[..., 3] > 0)


def _world_callout(position=(0.0, 0.0, 0.0), text="anchor"):
    return CompiledWorldAnnotation(
        text=text,
        position=position,
        layer=0,
        cell=None,
        color=(1.0, 0.0, 0.0),
        font_size=14,
        background=(0.0, 0.0, 0.0),
        padding=3,
    )


def test_world_callouts_project_with_sensor_and_avoid_anchor_overlap(tmp_path):
    source = Image.new("RGB", (240, 160), "white")
    camera = Perspective(
        location=(0, 0, 5),
        target=(0, 0, 0),
        up=(0, 1, 0),
        fov=90,
        fov_axis="y",
    )
    annotations = [_world_callout(), _world_callout(text="second")]
    result = composite_overlays(
        source, [], [], world_annotations=annotations, sensor=camera
    )

    assert np.all(np.asarray(result)[:, :, 3] == 255)
    assert result.getpixel((120, 80)) == (255, 0, 0, 255)
    # Distinct labels fit in different locations, neither occluding the anchor.
    dark = np.all(np.asarray(result)[:, :, :3] < 100, axis=2)
    assert dark.sum() > 100
    assert not dark[80, 120]
    assert np.any(dark[:70, 130:])
    assert np.any(dark[:70, :110])

    pale = composite_overlays(
        source,
        [],
        [],
        world_annotations=[
            replace(annotations[0], color=(1.0, 1.0, 1.0), background=None)
        ],
        sensor=camera,
    )
    assert np.any(np.asarray(pale)[:, :, :3] < 50)  # contrast stroke on white

    path = tmp_path / "world.png"
    source.save(path)
    assert composite_overlay_file(
        path, [], [], world_annotations=annotations[:1], sensor=camera
    )
    with Image.open(path) as encoded:
        assert encoded.getpixel((120, 80))[:3] == (255, 0, 0)
    assert not composite_overlay_file(
        tmp_path / "world.exr",
        [],
        [],
        world_annotations=annotations[:1],
        sensor=camera,
    )


def test_world_callout_renders_text_pixels_without_panel_or_arrow():
    source = Image.new("RGB", (240, 160), "white")
    camera = Perspective(
        location=(0, 0, 5), target=(0, 0, 0), up=(0, 1, 0), fov=90, fov_axis="y"
    )
    annotation = replace(
        _world_callout(text="glyph"),
        color=(0.0, 0.0, 0.0),
        background=None,
        arrow=False,
    )

    result = composite_overlays(
        source, [], [], world_annotations=[annotation], sensor=camera
    )

    assert np.any(np.all(np.asarray(result)[:, :, :3] < 100, axis=2))


@pytest.mark.parametrize("position", [(1.0, 0.0, 0.0), (0.0, -1.0, 0.0)])
def test_matrix_projection_rejects_right_and_bottom_edges(position):
    projected = _project_world_annotations(
        [_world_callout(position)],
        (240, 160),
        sensor=None,
        world_to_camera=np.eye(4),
        projection=np.eye(4),
    )

    assert projected == []


def test_callout_projection_uses_full_film_with_crop_offset():
    camera = Orthographic(location=(0, 0, 5), target=(0, 0, 0), up=(0, 1, 0), scale=4)
    projected = _project_world_annotations(
        [_world_callout()],
        (160, 100),
        sensor=camera,
        world_to_camera=None,
        projection=None,
        film_size=(240, 160),
        crop_offset=(20, 10),
    )

    assert projected[0][1:] == (100.0, 70.0)


def test_auto_callout_keeps_other_anchors_outside_its_panel():
    placement = _place_world_label(
        (200, 160), (60, 40), (400, 300), [], anchors=[(250, 120)]
    )

    assert placement is not None
    left, top, right, bottom = placement
    assert not (left <= 250 <= right and top <= 120 <= bottom)


def test_world_label_expands_beyond_mesh_before_hiding():
    def geometry_at(x, y):
        return 100 <= x < 320 and 80 <= y < 240

    placement = _place_world_label((210, 160), (60, 40), (420, 320), [], geometry_at)
    # Nearby candidates cover the mesh; the expanded upper-right candidate clears it.
    assert placement == (293, 37, 353, 77)


def test_world_label_spacing_and_compiled_order():
    occupied = []
    first = _place_world_label((200, 160), (60, 40), (400, 320), occupied)
    assert first == (220, 100, 280, 140)
    occupied.append(first)
    second = _place_world_label((200, 160), (60, 40), (400, 320), occupied)
    assert second == (120, 100, 180, 140)
    occupied.append(second)
    assert _place_world_label((200, 160), (60, 40), (400, 320), occupied) == (
        220,
        180,
        280,
        220,
    )


def test_world_label_footprint_rejects_geometry_at_panel_corner():
    # The first panel's centre is clear, but its upper-left footprint hits geometry.
    placement = _place_world_label(
        (200, 160),
        (60, 40),
        (400, 320),
        [],
        lambda x, y: 220 <= x < 223 and 100 <= y < 103,
    )
    assert placement == (120, 100, 180, 140)


def test_world_label_clamps_borders_without_covering_anchor():
    assert _place_world_label((395, 5), (60, 40), (400, 320), []) == (315, 6, 375, 46)
    assert _place_world_label((5, 315), (60, 40), (400, 320), []) == (25, 255, 85, 295)


def test_world_label_hides_when_viewport_is_crowded():
    assert (
        _place_world_label((200, 160), (60, 40), (400, 320), [(0, 0, 400, 320)]) is None
    )
    assert (
        _place_world_label((200, 160), (60, 40), (400, 320), [], lambda x, y: True)
        is None
    )
    assert _place_world_label((200, 160), (390, 40), (400, 320), []) is None


@pytest.mark.parametrize("transparent", [False, True])
def test_world_callout_avoids_foreground_and_preserves_arrow_color(transparent):
    source = Image.new("RGBA", (420, 320), (255, 255, 255, 0 if transparent else 255))
    pixels = np.asarray(source).copy()
    pixels[80:240, 100:320] = (150, 150, 150, 255)
    source = Image.fromarray(pixels)
    mask = np.zeros((320, 420), dtype=bool)
    mask[80:240, 100:320] = True
    result = composite_overlays(
        source,
        [],
        [],
        world_annotations=[_world_callout()],
        sensor=Orthographic(location=(0, 0, 5), target=(0, 0, 0), scale=2),
        geometry_mask=None if transparent else mask,
    )
    rgb = np.asarray(result)[:, :, :3]
    panel = np.all((rgb > 10) & (rgb < 60), axis=2)
    assert np.any(panel)
    assert not np.any(panel & mask)
    assert result.getpixel((210, 160)) == (255, 0, 0, 255)


def test_offset_label_origin_faces_the_anchor():
    # (0, -10): bottom edge 10 px above the anchor, horizontally centered.
    assert _offset_label_origin((200, 150), (60, 26), (0, -10)) == (170, 114)
    # Rightward offset uses the left edge and centers vertically.
    assert _offset_label_origin((200, 150), (60, 26), (10, 0)) == (210, 137)
    # Leftward offset uses the right edge.
    assert _offset_label_origin((200, 150), (60, 26), (-8, 4)) == (132, 154)


def test_world_callout_relative_offset_placement_and_optional_arrow():
    source = Image.new("RGBA", (400, 300), (255, 255, 255, 255))
    camera = Orthographic(location=(0, 0, 5), target=(0, 0, 0), scale=2)
    # Anchor at (0, 0, 0) projects to (200, 150). offset=(0, -10) must sit
    # the panel above that point instead of covering it.
    above = CompiledWorldAnnotation(
        text="OffsetText",
        position=(0.0, 0.0, 0.0),
        layer=0,
        cell=None,
        color=(1.0, 0.0, 0.0),
        font_size=14,
        background=(0.0, 0.0, 0.0),
        padding=4,
        offset=(0.0, -10.0),
        arrow=False,
    )
    result = composite_overlays(
        source, [], [], world_annotations=[above], sensor=camera
    )
    assert result.getpixel((200, 150)) == (255, 255, 255, 255)
    assert result.getpixel((200, 135))[:3] == (35, 35, 35)
    panel = np.all(
        (np.asarray(result)[:, :, :3] > 20) & (np.asarray(result)[:, :, :3] < 50),
        axis=2,
    )
    rows = np.where(panel)[0]
    assert rows.size
    assert 150 - int(rows.max()) >= 10

    with_arrow = composite_overlays(
        source, [], [], world_annotations=[replace(above, arrow=True)], sensor=camera
    )
    assert with_arrow.getpixel((200, 150)) != (255, 255, 255, 255)
    assert with_arrow.getpixel((200, 135))[:3] == (35, 35, 35)


def test_world_callout_geometry_callback_precedes_mask_and_file_forwards(tmp_path):
    source = Image.new("RGB", (240, 160), "white")
    camera = Orthographic(location=(0, 0, 5), target=(0, 0, 0), scale=2)
    mask = np.ones((160, 240), dtype=bool)
    hidden = composite_overlays(
        source,
        [],
        [],
        world_annotations=[_world_callout()],
        sensor=camera,
        geometry_mask=mask,
    )
    assert hidden.tobytes() == source.convert("RGBA").tobytes()
    path = tmp_path / "ray-callout.png"
    source.save(path)
    assert composite_overlay_file(
        path,
        [],
        [],
        world_annotations=[_world_callout()],
        sensor=camera,
        geometry_mask=mask,
        geometry_at=lambda x, y: False,
    )
    with Image.open(path) as result:
        assert result.getpixel((120, 80))[:3] == (255, 0, 0)


def test_world_callout_uses_empty_right_legend_gutter():
    source = Image.new("RGBA", (64, 400), (255, 255, 255, 255))
    legend = CompiledLegend(
        title="Value",
        units=None,
        categories=False,
        domain=(0.0, 1.0),
        values=(0.0, 0.5, 1.0),
        labels=("0", "0.5", "1"),
        colors=((0.0, 0.0, 1.0), (1.0, 0.0, 0.0)),
        position="right",
        width=120,
        scale=(),
    )
    camera = Orthographic(location=(0, 0, 5), target=(0, 0, 0), scale=2)
    result = composite_overlays(
        source,
        [legend],
        [],
        world_annotations=[_world_callout()],
        sensor=camera,
        geometry_mask=np.ones((400, 64), dtype=bool),
    )

    assert result.size == (184, 400)
    pixels = np.asarray(result)
    red_text = (pixels[..., 0] > 150) & (pixels[..., 1] < 80) & (pixels[..., 2] < 80)
    assert np.any(red_text[258:, 64:])


def test_world_callout_avoids_fixed_annotation_and_legend():
    source = Image.new("RGB", (400, 320), "white")
    camera = Orthographic(location=(0, 0, 5), target=(0, 0, 0), scale=2)
    fixed = CompiledAnnotation(
        text="fixed",
        position=(0.55, 0.35),
        color=(0.0, 0.0, 1.0),
        font_size=14,
        anchor="left",
        background=(0.0, 1.0, 0.0),
        padding=8,
    )
    legend = CompiledLegend(
        title="Legend",
        units=None,
        categories=False,
        domain=(0.0, 1.0),
        values=(0.0, 1.0),
        labels=("0", "1"),
        colors=((0.0, 0.0, 1.0), (1.0, 0.0, 0.0)),
        position="left",
        width=190,
        scale=(),
    )
    result = composite_overlays(
        source,
        [legend],
        [fixed],
        world_annotations=[_world_callout()],
        sensor=camera,
    )
    rgb = np.asarray(result)[:, :, :3]
    panel = np.all((rgb > 10) & (rgb < 60), axis=2)
    # The fixed annotation blocks upper-right and the legend blocks upper-left.
    assert np.any(panel[180:, 220:])
    assert not np.any(panel[:150])


def test_world_callout_wraps_multiline_text_inside_viewport():
    source = Image.new("RGB", (400, 320), "white")
    result = composite_overlays(
        source,
        [],
        [],
        world_annotations=[_world_callout(text="abcdefghij" * 10 + "\nlast")],
        sensor=Orthographic(location=(0, 0, 5), target=(0, 0, 0), scale=2),
    )
    rgb = np.asarray(result)[:, :, :3]
    panel = np.all((rgb > 10) & (rgb < 60), axis=2)
    ys, xs = np.where(panel)
    assert xs.max() - xs.min() <= 146  # 35% content width plus padding
    assert ys.max() - ys.min() >= 4 * 14 * 1.25 + 6
    assert xs.min() >= 6 and xs.max() <= 394
    assert ys.min() >= 6 and ys.max() <= 314


def test_world_callouts_follow_camera_and_reject_clipped_anchors():
    source = Image.new("RGB", (240, 160), "white")
    camera = Orthographic(
        location=(0, 0, 5),
        target=(0, 0, 0),
        up=(0, 1, 0),
        scale=2,
    )
    annotations = [
        _world_callout((0.5, 0, 0)),
        _world_callout((0, 0.25, 0), "height"),
        _world_callout((0, 0, 6), "behind"),
        _world_callout((8, 0, 0), "outside"),
    ]
    result = composite_overlays(
        source, [], [], world_annotations=annotations, sensor=camera
    )
    assert result.getpixel((160, 80)) == (255, 0, 0, 255)
    # A scale of 2 spans 160 vertical pixels; 0.25 up moves 20 pixels.
    assert result.getpixel((120, 60)) == (255, 0, 0, 255)
    facing_right = replace(camera, target=(0.5, 0, 0))
    turned = composite_overlays(
        source, [], [], world_annotations=annotations[:1], sensor=facing_right
    )
    assert turned.getpixel((120, 80)) == (255, 0, 0, 255)
    assert turned.getpixel((160, 80)) != result.getpixel((160, 80))
    hidden = composite_overlays(
        source, [], [], world_annotations=annotations[2:], sensor=camera
    )
    assert hidden.tobytes() == source.convert("RGBA").tobytes()


def test_world_callouts_use_capture_camera_matrices():
    source = Image.new("RGB", (240, 160), "white")
    view = np.eye(4)
    view[2, 3] = -5
    projection = np.eye(4)
    projection[0, 0] = 0.5
    projection[2, 2] = -0.1
    camera = Orthographic(location=(0, 0, 5), target=(0, 0, 0), scale=2)
    result = composite_overlays(
        source,
        [],
        [],
        world_annotations=[_world_callout((1, 0, 0))],
        sensor=camera,
        world_to_camera=view,
        projection=projection,
    )
    assert result.getpixel((180, 80)) == (255, 0, 0, 255)
    assert result.getpixel((120, 80)) == (255, 255, 255, 255)
    view[0, 3] = -1
    shifted = composite_overlays(
        source,
        [],
        [],
        world_annotations=[_world_callout((1, 0, 0))],
        world_to_camera=view,
        projection=projection,
    )
    assert shifted.getpixel((120, 80)) == (255, 0, 0, 255)


def test_raster_overlay_preserves_transparent_render_background(tmp_path):
    legend = CompiledLegend(
        title="Value",
        units=None,
        categories=False,
        domain=(0.0, 1.0),
        values=(0.0, 1.0),
        labels=("0", "1"),
        colors=((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)),
        position="right",
        width=80,
        scale=(),
    )
    source = Image.new("RGBA", (200, 120), (255, 0, 0, 0))
    source.putpixel((5, 5), (255, 0, 0, 255))

    result = composite_overlays(source, [legend], [])

    assert result.size == source.size
    assert result.getpixel((0, 0))[3] == 0
    assert 0 < result.getpixel((113, 8))[3] < 148
    assert result.getpixel((5, 5)) == (255, 0, 0, 255)
    assert result.getpixel((112, 8))[3] == 0
    assert result.getpixel((120, 16))[3] == 148

    path = tmp_path / "transparent.png"
    source.save(path)
    assert composite_overlay_file(path, [legend], [])
    with Image.open(path) as encoded:
        assert encoded.mode == "RGBA"
        assert encoded.size == source.size
        assert encoded.getpixel((0, 0))[3] == 0


def test_webgl_embeds_semantic_overlay_metadata(tmp_path):
    layer = (
        hkw.layer(_scalar_mesh())
        .material(
            "Diffuse",
            hkw.texture.ScalarField(
                hkw.attribute("temperature", unit="K"),
                legend=hkw.Legend(title="Heat"),
            ),
        )
        .annotate("simulation A", position=(0.5, 0.05), anchor="center")
    )
    output = tmp_path / "viewer.html"

    hkw.render(layer, filename=output, backend="webgl")
    html = output.read_text(encoding="utf-8")

    assert "const LEGENDS" in html
    assert "const ANNOTATIONS" in html
    assert '"title": "Heat"' in html
    assert '"units": "K"' in html
    assert '"text": "simulation A"' in html
    assert "buildSemanticOverlays()" in html
    assert "{{LEGENDS_JSON}}" not in html


def test_webgl_escapes_html_and_inline_script_payloads(tmp_path):
    script_payload = "</script><script>globalThis.hakowanInjected=true</script>"
    title_payload = "</title><script>globalThis.hakowanTitleInjected=true</script>"
    layer = hkw.layer(_scalar_mesh()).annotate(script_payload)
    output = tmp_path / "viewer.html"

    hkw.render(layer, filename=output, backend="webgl", title=title_payload)
    html = output.read_text(encoding="utf-8")

    assert script_payload not in html
    assert "\\u003c/script\\u003e" in html
    assert title_payload not in html
    assert "&lt;/title&gt;" in html


def test_overlay_schema_round_trip():
    mesh = _scalar_mesh()
    layer = (
        hkw.layer(mesh)
        .material(
            "Diffuse",
            hkw.texture.ScalarField(
                hkw.attribute("temperature", unit="Pa"),
                legend=hkw.Legend(title="Pressure", position="left"),
            ),
        )
        .annotate("peak", position=(0.8, 0.2), anchor="right")
    )

    spec = hkw.to_spec(layer, data_ids={id(mesh): "mesh"})
    restored = hkw.from_spec(spec, data_resolver={"mesh": mesh})
    round_trip = hkw.to_spec(restored, data_ids={id(mesh): "mesh"})

    assert round_trip.to_json(canonical=True) == spec.to_json(canonical=True)
    payload = spec.to_dict()
    json.dumps(payload)
    assert "annotations" in payload["root"]["spec"]


def test_observation_manifest_contains_semantic_metadata(playwright_browser):
    layer = (
        hkw.layer(_scalar_mesh())
        .material("Diffuse", hkw.texture.ScalarField("temperature"))
        .annotate("note")
        .annotate(hkw.WorldAnnotation("world", (0.0, 0.0, 0.0)))
    )

    observation = hkw.observe(
        layer, views=["front"], passes=["beauty"], resolution=(48, 48)
    )

    assert observation.manifest["legends"][0]["title"] == "temperature"
    assert observation.manifest["annotations"][0]["text"] == "note"
    assert observation.manifest["world_annotations"][0]["text"] == "world"
    assert observation.manifest["world_annotations"][0]["layer"] == 0


def test_observation_projects_world_callout_only_in_beauty(playwright_browser):
    layer = hkw.layer(_scalar_mesh()).annotate(
        hkw.WorldAnnotation(
            "vertex", (0.25, 0.25, 0.0), color="red", background="black"
        )
    )
    observation = hkw.observe(
        layer,
        views=["front"],
        passes=["beauty", "normal"],
        resolution=(240, 180),
    )
    beauty = observation.snapshot("front", "beauty")
    normal = observation.snapshot("front", "normal")
    position = observation.manifest["world_annotations"][0]["position"]
    clip = beauty.projection @ beauty.world_to_camera @ np.array([*position, 1.0])
    px = round((clip[0] / clip[3] + 1) * beauty.image.width / 2)
    py = round((1 - clip[1] / clip[3]) * beauty.image.height / 2)

    assert beauty.image.getpixel((px, py))[:3] == (255, 0, 0)
    assert normal.image.getpixel((px, py))[:3] != (255, 0, 0)
    assert observation.manifest["world_annotations"][0]["text"] == "vertex"
