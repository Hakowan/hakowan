import os
import sys
from pathlib import Path

import numpy as np
import pytest

import hakowan as hkw


WINDOWS_CI = sys.platform == "win32" and os.environ.get("CI") == "true"


def test_studio_envmap_writes_hdr_with_requested_settings(tmp_path):
    path = tmp_path / "studio.hdr"
    env = hkw.studio_envmap(
        path,
        background_color="#b8d7ef",
        horizon_color="#edf6ff",
        softbox_color="white",
        softbox_intensity=8.0,
        softbox_positions=((0.25, 0.4),),
        softbox_size=(0.2, 0.3),
        resolution=(64, 32),
        scale=1.5,
        up=(0, 0, 1),
        rotation=90.0,
    )

    assert env.filename == path.resolve()
    assert env.scale == pytest.approx(1.5)
    np.testing.assert_array_equal(env.up, (0, 0, 1))
    assert env.rotation == pytest.approx(90.0)
    assert path.read_bytes().startswith(b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe")


@pytest.mark.skipif(
    WINDOWS_CI, reason="Mitsuba/Dr.Jit crashes during Python shutdown on Windows CI"
)
def test_studio_envmap_hdr_loads_in_mitsuba_when_available(tmp_path):
    mi = pytest.importorskip("mitsuba", reason="mitsuba not installed")
    env = hkw.studio_envmap(tmp_path / "studio.hdr", resolution=(64, 32))
    bitmap = mi.Bitmap(str(env.filename))
    image = np.asarray(bitmap)
    assert image.shape == (32, 64, 3)
    assert np.isfinite(image).all()
    assert image.max() > 1.0  # HDR softboxes exceed display white.

    from hakowan.backends.mitsuba.emitter import generate_emitter_config
    from hakowan.backends.mitsuba.render import ensure_variant

    ensure_variant()
    minimum = hkw.studio_envmap(tmp_path / "minimum.hdr", resolution=(8, 3))
    mi.load_dict(generate_emitter_config(minimum))


def test_studio_envmap_softbox_spec_changes_generated_file(tmp_path):
    first = hkw.studio_envmap(
        tmp_path / "one.hdr",
        resolution=(64, 32),
        softbox_positions=((0.2, 0.5),),
        softbox_intensity=2.0,
    )
    second = hkw.studio_envmap(
        tmp_path / "two.hdr",
        resolution=(64, 32),
        softbox_positions=((0.7, 0.5),),
        softbox_intensity=8.0,
    )
    assert first.filename.read_bytes() != second.filename.read_bytes()


def test_studio_envmap_refuses_to_overwrite_by_default(tmp_path):
    path = tmp_path / "studio.hdr"
    hkw.studio_envmap(path, resolution=(64, 32))

    with pytest.raises(FileExistsError):
        hkw.studio_envmap(path, resolution=(64, 32))


def test_studio_envmap_does_not_overwrite_a_concurrent_writer(monkeypatch, tmp_path):
    path = tmp_path / "studio.hdr"
    competing_data = b"created by another writer"
    original_open = Path.open

    def open_after_competing_create(filename, *args, **kwargs):
        if filename == path:
            # Simulate another writer winning after the initial existence check.
            with original_open(path, "xb") as stream:
                stream.write(competing_data)
        return original_open(filename, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", open_after_competing_create)
        with pytest.raises(FileExistsError):
            hkw.studio_envmap(path, resolution=(64, 32))

    assert path.read_bytes() == competing_data


def test_studio_envmap_removes_partial_file_after_failed_write(monkeypatch, tmp_path):
    from hakowan.setup import studio

    path = tmp_path / "studio.hdr"

    def fail_after_open(values):
        raise OSError("No space left on device")

    with monkeypatch.context() as patch:
        patch.setattr(studio, "_softbox_channel", fail_after_open)
        with pytest.raises(OSError, match="No space left"):
            hkw.studio_envmap(path, resolution=(64, 32))

    assert not path.exists()
    # A retry must not be blocked by a leftover partial file.
    hkw.studio_envmap(path, resolution=(64, 32))
    assert path.stat().st_size > 0


def test_studio_envmap_does_not_follow_existing_dangling_symlink(tmp_path):
    path = tmp_path / "studio.hdr"
    destination = tmp_path / "missing.hdr"
    try:
        path.symlink_to(destination)
    except (NotImplementedError, OSError):
        pytest.skip("Symlinks are not available")

    with pytest.raises(FileExistsError):
        hkw.studio_envmap(path, resolution=(64, 32))

    assert path.is_symlink()
    assert not destination.exists()


def test_studio_envmap_validates_resolution_and_softboxes(tmp_path):
    with pytest.raises(ValueError, match="resolution"):
        hkw.studio_envmap(tmp_path / "bad.hdr", resolution=(4, 32))
    with pytest.raises(ValueError, match="resolution"):
        hkw.studio_envmap(tmp_path / "too-short.hdr", resolution=(64, 2))

    with pytest.raises(ValueError, match="softbox_positions"):
        hkw.studio_envmap(
            tmp_path / "bad-position.hdr",
            resolution=(64, 32),
            softbox_positions=((1.0, 0.5),),
        )


@pytest.mark.parametrize("overwrite", [False, True], ids=["new", "existing"])
@pytest.mark.parametrize(
    ("options", "message"),
    [({"scale": -1}, "Environment scale"), ({"up": (0, 0, 0)}, "Environment up")],
)
def test_studio_envmap_invalid_emitter_does_not_touch_destination(
    tmp_path, overwrite, options, message
):
    path = tmp_path / "output" / "studio.hdr"
    original = b"existing environment map"
    if overwrite:
        path.parent.mkdir()
        path.write_bytes(original)

    with pytest.raises(ValueError, match=message):
        hkw.studio_envmap(path, resolution=(64, 32), overwrite=overwrite, **options)

    if overwrite:
        assert path.read_bytes() == original
    else:
        assert not path.parent.exists()

    hkw.studio_envmap(path, resolution=(64, 32), overwrite=overwrite)
    assert path.read_bytes().startswith(b"#?RADIANCE\n")


@pytest.mark.skipif(WINDOWS_CI, reason="bpy crashes on Windows CI runners")
def test_studio_envmap_hdr_loads_in_blender_when_available(tmp_path):
    bpy = pytest.importorskip("bpy")
    env = hkw.studio_envmap(tmp_path / "studio.hdr", resolution=(64, 32))
    image = bpy.data.images.load(str(env.filename), check_existing=False)
    try:
        assert tuple(image.size) == (64, 32)
    finally:
        bpy.data.images.remove(image)
