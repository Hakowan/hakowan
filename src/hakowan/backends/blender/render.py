"""Blender rendering backend implementation."""

from ...common import logger
from ...common.image_io import check_supported_suffix, convert_image, is_hdr_suffix
from ...common.output import manage_native_output
from ...common.overlay import composite_overlay_file
from ...compiler import Scene
from ...setup import Config
from ...setup.render_pass import ALBEDO, DEPTH, NORMAL, FACET_ID, aov_path
from .. import RenderBackend

import tempfile
from pathlib import Path
from typing import Any

import bpy
import mathutils
import numpy as np
from .geometry import _GeometryMixin
from .materials import _MaterialMixin
from .scene import _SceneMixin


def _hit_blocks_callout(obj, face_index: int) -> bool:
    """Whether a ray hit belongs to a material-visible Blender surface."""
    if obj is None or face_index < 0:
        return True
    try:
        polygon = obj.data.polygons[face_index]
        material_index = polygon.material_index
        material = obj.material_slots[material_index].material
    except (AttributeError, IndexError, TypeError):
        return True
    if material is None:
        return True
    return bool(material.get("_hakowan_callout_occluder", True))


def _world_geometry_at(camera, projection, size: tuple[int, int]):
    """Return a screen-pixel ray test for visible geometry in the clip range."""
    width, height = size
    inverse_projection = projection.inverted()
    camera_world = camera.matrix_world.copy()
    camera_origin = camera_world.translation.copy()
    camera_forward = camera_world.to_3x3() @ mathutils.Vector((0.0, 0.0, -1.0))
    camera_forward.normalize()
    orthographic = camera.data.type == "ORTHO"
    near_clip = float(camera.data.clip_start)
    far_clip = float(camera.data.clip_end)
    render_scene = bpy.context.scene
    depsgraph = bpy.context.evaluated_depsgraph_get()

    def has_geometry(x: float, y: float) -> bool:
        clip = mathutils.Vector((2 * x / width - 1, 1 - 2 * y / height, -1, 1))
        camera_point = inverse_projection @ clip
        if abs(camera_point.w) < 1e-12:
            return False
        camera_point /= camera_point.w
        near_point = camera_world @ mathutils.Vector(
            (camera_point.x, camera_point.y, camera_point.z)
        )
        if orthographic:
            origin, direction = near_point, camera_forward.copy()
            max_distance = far_clip - near_clip
        else:
            direction = near_point - camera_origin
            if direction.length_squared == 0:
                return False
            direction.normalize()
            cosine = direction.dot(camera_forward)
            if cosine <= 1e-12:
                return False
            origin = near_point
            max_distance = (far_clip - near_clip) / cosine

        for _ in range(64):
            hit, location, _, face_index, obj, _ = render_scene.ray_cast(
                depsgraph, origin, direction, distance=max_distance
            )
            if not hit:
                return False
            if _hit_blocks_callout(obj, face_index):
                return True
            travelled = (location - origin).length
            advance = max(1e-5, travelled * 1e-6)
            origin = location + direction * advance
            max_distance -= travelled + advance
            if max_distance <= 0:
                return False
        return False

    return has_geometry


class BlenderBackend(_GeometryMixin, _MaterialMixin, _SceneMixin, RenderBackend):
    """Blender rendering backend.

    Supports:
    - Surface marks (meshes) and curve marks (edges and vector fields)
    - Materials: Diffuse, Plastic, RoughPlastic, Principled, ThinPrincipled,
      Conductor, RoughConductor, Dielectric, ThinDielectric, RoughDielectric, Hair
    - Two-sided materials
    - Textures: ScalarField, Checkerboard, Image
    - Normal maps and bump maps
    - Camera: Perspective (with fov_axis), Orthographic, ThinLens (DOF),
      arbitrary up-vector
    - Render passes: albedo, depth, normal, facet ID
    - Lighting setup
    """

    SUPPORTED_PASSES = frozenset({ALBEDO, DEPTH, NORMAL, FACET_ID})

    def render(
        self,
        scene: Scene,
        config: Config,
        filename: Path | str | None = None,
        *,
        blender_engine: str = "CYCLES",
        environment_visible: bool | None = None,
        blend_file: Path | str | None = None,
        **kwargs: Any,
    ) -> Any:
        """Render scene using Blender.

        The main image is always rendered first.  When ``config`` enables
        optional passes, additional outputs are written alongside it:

        - **albedo / depth / normal** – extracted from view-layer passes via
          the Blender compositor in the *same* render call.
        - **facet_id** – a second, independent render pass using flat
          Emission shaders and EEVEE, rendered losslessly (no gamma, AA,
          pixel filtering, or dithering).  Written to ``<stem>_facet_id<ext>``.

        Args:
            scene: Compiled scene (iterable of :class:`View` objects).
            config: Rendering configuration, including pass flags and camera
                / film / sampler settings.
            filename: Output image path.  Parent directories are created
                automatically.  Pass ``None`` to render without saving.
            blender_engine: Blender render engine — ``"CYCLES"`` (default) or
                ``"BLENDER_EEVEE"``.
            environment_visible: Override whether the environment map is visible
                to the camera; ``None`` inherits Config.
            blend_file: If provided, save the Blender scene to this path before
                rendering (useful for debugging).
            **kwargs: Rejected compatibility catch-all for unknown options.

        Returns:
            The rendered :class:`PIL.Image.Image` (beauty output, including any
            composited overlays).
        """
        if kwargs:
            raise TypeError(
                f"render() got unexpected keyword argument(s): {list(kwargs)}"
            )
        if environment_visible is None:
            environment_visible = config.environment_visible
        logger.info("Starting Blender rendering...")

        # Select the engine before building engine-specific materials.
        self._clear_scene()
        self._setup_render_settings(
            config,
            engine=blender_engine,
            environment_visible=environment_visible,
        )

        # Create objects from views
        for i, view in enumerate(scene):
            self._create_view_object(view, i)

        # Setup camera
        self._setup_camera(config)

        # Setup lighting
        self._setup_lighting(config)

        # Save .blend file if requested (for debugging)
        if blend_file is not None:
            if isinstance(blend_file, str):
                blend_file = Path(blend_file)
            self._save_blend_file(blend_file)

        # Render
        renames = []
        _temp_blend: Path | None = None
        render_filename: Path | None = None
        out_suffix: str | None = None
        _tmp_render_dir: tempfile.TemporaryDirectory | None = None
        actual_target_path: Path
        if filename is not None:
            actual_target_path = Path(filename)
        else:
            _tmp_render_dir = tempfile.TemporaryDirectory(prefix="hakowan_blender_")
            actual_target_path = Path(_tmp_render_dir.name) / "render.png"

        # Reject unwritable formats up front, before spending a render.
        out_suffix = check_supported_suffix(actual_target_path)
        actual_target_path.parent.mkdir(parents=True, exist_ok=True)

        # Blender encodes LDR output as PNG and HDR as OpenEXR. Any other
        # requested format (e.g. .webp/.jpg/.tif) is produced afterwards by
        # re-encoding the PNG with Pillow (see _finalize_outputs).
        render_suffix = out_suffix if is_hdr_suffix(out_suffix) else ".png"
        if render_suffix == out_suffix and filename is not None:
            # No conversion needed: write straight to the destination.
            render_dir = actual_target_path.parent
        else:
            # Render the PNG intermediate(s) into a private temp dir so they
            # never overwrite the user's own files (e.g. a pre-existing
            # ``foo.png`` while rendering ``foo.webp``); convert into place
            # afterwards.
            if _tmp_render_dir is None:
                _tmp_render_dir = tempfile.TemporaryDirectory(prefix="hakowan_blender_")
            render_dir = Path(_tmp_render_dir.name)
        render_filename = render_dir / (actual_target_path.stem + render_suffix)

        bpy.context.scene.render.filepath = str(render_filename.resolve())
        bpy.context.scene.render.image_settings.file_format = (
            "OPEN_EXR" if render_suffix == ".exr" else "PNG"
        )
        # In headless bpy, bpy.data.filepath is empty so Blender has no
        # "home directory" and the compositor File Output node writes bare
        # filenames with no directory.  Save a temporary .blend file into
        # the render directory so that '//' resolves to render_dir.
        _temp_blend = render_dir / ".hakowan_compositor.blend"
        with manage_native_output(logger, prefix="blender"):
            bpy.ops.wm.save_as_mainfile(filepath=str(_temp_blend), compress=False)
        renames = self._setup_compositor_passes(config, render_filename)

        logger.info("Rendering with Blender...")
        with manage_native_output(logger, prefix="blender"):
            bpy.ops.render.render(write_still=True)
        logger.info(f"Rendering saved to {render_filename}")

        # Move pass files if needed (src == final means already in the right place).
        if renames:
            import shutil

            assert render_filename is not None
            output_dir = render_filename.parent
            for pass_name, final in renames:
                src = output_dir / pass_name
                if src.exists():
                    if src != final:
                        shutil.move(str(src), str(final))
                    logger.info(f"Pass saved to {final}")
                else:
                    logger.warning(f"Pass file not found: {pass_name}")

        # Depth pass: turn the raw-Z + alpha EXR sidecar into the final depth
        # image (foreground-only normalization). Produces <stem>_depth<render
        # suffix>; _finalize_outputs re-encodes it to the user's format if needed.
        if config.depth and render_filename is not None:
            self._postprocess_depth(render_filename)

        # Facet-ID pass: second render with flat ID-color materials.
        if config.facet_id and render_filename is not None:
            self._render_facet_id_pass(render_filename)

        # Remove the temporary .blend file used to anchor '//' path resolution.
        if _temp_blend is not None and _temp_blend.exists():
            _temp_blend.unlink()

        geometry_mask: np.ndarray | None = None
        if (
            scene.world_annotations
            and render_filename is not None
            and not is_hdr_suffix(render_filename.suffix.lower())
        ):
            from PIL import Image as PILImage

            with PILImage.open(render_filename) as rendered:
                alpha = np.asarray(rendered.convert("RGBA").getchannel("A"))
            if np.any(alpha < 255):
                geometry_mask = alpha > 0

        # Convert Blender's native PNG output into the user's requested format
        # when it differs (e.g. .webp/.jpg). EXR and PNG need no conversion.
        if render_filename is not None and render_filename.suffix.lower() != out_suffix:
            self._finalize_outputs(config, render_filename, actual_target_path)

        camera_matrices = {}
        geometry_at = None
        if scene.world_annotations and not is_hdr_suffix(
            actual_target_path.suffix.lower()
        ):
            camera = bpy.context.scene.camera
            scene_render = bpy.context.scene.render
            projection = camera.calc_matrix_camera(
                bpy.context.evaluated_depsgraph_get(),
                x=config.film.width,
                y=config.film.height,
                scale_x=scene_render.pixel_aspect_x,
                scale_y=scene_render.pixel_aspect_y,
            )
            camera_matrices = {
                "world_to_camera": camera.matrix_world.inverted(),
                "projection": projection,
            }
            if geometry_mask is None:
                geometry_at = _world_geometry_at(
                    camera, projection, (config.film.width, config.film.height)
                )
        if not composite_overlay_file(
            actual_target_path,
            scene.legends,
            scene.annotations,
            config.background,
            world_annotations=scene.world_annotations,
            geometry_mask=geometry_mask,
            geometry_at=geometry_at,
            **camera_matrices,
        ):
            logger.warning(
                "Legends and annotations (including world annotations) are not "
                "composited into HDR output; use PNG or another "
                "Pillow-supported format."
            )

        from PIL import Image as PILImage

        with PILImage.open(actual_target_path) as im:
            image = im.copy()

        # Drop the private intermediate render directory, if one was used.
        if _tmp_render_dir is not None:
            _tmp_render_dir.cleanup()

        return image

    def _finalize_outputs(
        self, config: Config, render_filename: Path, filename: Path
    ) -> None:
        """Re-encode Blender's native PNG output into the user's image format.

        Blender renders LDR passes as PNG (``render_filename``); when the user
        requested another Pillow-writable format (``filename``), each produced
        file — the main image and every enabled sidecar pass — is converted with
        Pillow and the PNG intermediate removed.

        Args:
            config: Rendering configuration (which passes were produced).
            render_filename: Path Blender actually wrote (``<stem>.png``).
            filename: User-requested output path (``<stem>.<ext>``).
        """
        pairs: list[tuple[Path, Path]] = [(render_filename, filename)]
        for enabled, render_pass in (
            (config.albedo, ALBEDO),
            (config.depth, DEPTH),
            (config.normal, NORMAL),
            (config.facet_id, FACET_ID),
        ):
            if not enabled:
                continue
            dst = aov_path(filename, render_pass)
            if render_pass.discrete:
                # Discrete ID passes (FACET_ID.discrete) must stay lossless: a
                # lossy user format (.jpg/.webp/...) would corrupt the encoded
                # IDs and break picking/segmentation. Keep them as PNG, ignoring
                # the main output's suffix.
                logger.warning(
                    f"Discrete pass {render_pass.name} must remain lossless; "
                    f"ignoring user-requested format {filename.suffix} and saving as PNG."
                )
                dst = dst.with_suffix(".png")
            pairs.append((aov_path(render_filename, render_pass), dst))

        for src, dst in pairs:
            if not src.exists():
                logger.warning(f"Expected render output missing: {src}")
                continue
            convert_image(src, dst)
            if src != dst:
                src.unlink()
            logger.info(f"Saved to {dst}")

    def _postprocess_depth(self, render_filename: Path) -> None:
        """Build the depth sidecar from the raw-Z + alpha EXR.

        The compositor writes ``<stem>_depth_raw.exr`` carrying linear camera
        depth in RGB and the foreground mask in alpha (see
        ``_setup_compositor_passes``). Normalizing depth across the whole frame
        lets the far-clip background dominate the range and flattens the object's
        relief, so this normalizes over foreground pixels only (nearest → white,
        farthest → black) and paints the background flat white. The result is
        written to ``<stem>_depth<render_suffix>``; ``_finalize_outputs`` then
        re-encodes it to the user's requested format when they differ.

        Args:
            render_filename: Native render path (``<stem><render_suffix>``).
        """
        import numpy as np

        raw = render_filename.with_name(render_filename.stem + "_depth_raw.exr")
        out = aov_path(render_filename, DEPTH)
        if not raw.exists():
            logger.warning(f"Depth pass raw EXR not found: {raw}")
            return

        img = bpy.data.images.load(str(raw))
        try:
            width, height = img.size
            px = np.array(img.pixels[:], dtype=np.float32).reshape(height, width, 4)
        finally:
            bpy.data.images.remove(img)

        z = px[..., 0]
        # Use only fully-covered pixels to set the range and shade the object.
        # Anti-aliased silhouette pixels have partial alpha and a Z averaged with
        # the far-clip background sentinel (~1e9), which would otherwise blow out
        # the normalization range and flatten all real depth to a single value.
        mask = px[..., 3] > 0.99

        # Background (and AA edges) default to white; foreground is normalized to
        # its own depth range so the object's relief uses the full tonal range.
        vis = np.ones((height, width), dtype=np.float32)
        if mask.any():
            fg = z[mask]
            z_min = float(fg.min())
            z_max = float(fg.max())
            if z_max > z_min:
                norm = np.clip((z - z_min) / (z_max - z_min), 0.0, 1.0)
            else:
                norm = np.zeros_like(z)
            # Nearest (smallest Z) → white, farthest → black.
            vis[mask] = 1.0 - norm[mask]

        if out.suffix.lower() == ".exr":
            rgba = np.empty((height, width, 4), dtype=np.float32)
            rgba[..., 0] = rgba[..., 1] = rgba[..., 2] = vis
            rgba[..., 3] = 1.0
            out_img = bpy.data.images.new(
                "hakowan_depth", width, height, alpha=True, float_buffer=True
            )
            try:
                out_img.colorspace_settings.name = "Non-Color"
                out_img.pixels = rgba.ravel()
                out_img.file_format = "OPEN_EXR"
                out_img.filepath_raw = str(out)
                out_img.save()
            finally:
                bpy.data.images.remove(out_img)
        else:
            from PIL import Image as PILImage

            # Blender pixels are bottom-up; PIL expects the top row first.
            u8 = (np.clip(np.flipud(vis), 0.0, 1.0) * 255.0 + 0.5).astype("uint8")
            PILImage.fromarray(u8, mode="L").save(str(out))

        logger.info(f"Depth pass saved to {out}")
        raw.unlink()

    def _clear_scene(self):
        """Clear all objects, meshes, materials from Blender scene."""
        # Delete all objects
        bpy.ops.object.select_all(action="SELECT")
        bpy.ops.object.delete()

        # Clear orphaned data
        for mesh in bpy.data.meshes:
            bpy.data.meshes.remove(mesh)
        # Curve datablocks (streamline/vector-field beveled curves) and hair
        # Curves (fur strands) are not tied to meshes, so purge them explicitly
        # or they leak and their names collide across renders.
        for curve in bpy.data.curves:
            bpy.data.curves.remove(curve)
        for hair in bpy.data.hair_curves:
            bpy.data.hair_curves.remove(hair)
        for material in bpy.data.materials:
            bpy.data.materials.remove(material)
        for light in bpy.data.lights:
            bpy.data.lights.remove(light)
        # Clear effect entries as well as their node groups; removing a group
        # alone leaves an empty entry in the compositor stack.
        bpy.context.scene.compositor_effects.clear()
        for node_group in bpy.data.node_groups:
            bpy.data.node_groups.remove(node_group)
