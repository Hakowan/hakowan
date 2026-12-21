"""Camera, lighting, render-settings, compositor and render-pass setup."""

from typing import Literal, cast

from ...common import logger
from ...common.output import manage_native_output
from ...setup import Config
from ...setup.render_pass import FACET_ID, aov_path

from contextlib import contextmanager, nullcontext
from pathlib import Path
import numpy as np

import bpy
import mathutils
from ._common import _ensure_nodes


def _align_y_to(up: np.ndarray) -> np.ndarray:
    """Rotation matrix mapping +Y onto the (unit) ``up`` vector (Rodrigues).

    Mirrors ``backends/mitsuba/utils.rotation([0,1,0], up)`` and
    ``backends/webgl/envmap._align_y_to`` so the three backends share one
    envmap up-alignment convention.
    """
    y = np.array([0.0, 1.0, 0.0])
    n = float(np.linalg.norm(up))
    if n < 1e-12:
        return np.eye(3)
    u = up / n
    cos_a = float(np.dot(y, u))
    if cos_a > 1.0 - 1e-9:
        return np.eye(3)
    if cos_a < -1.0 + 1e-9:
        return np.diag([1.0, -1.0, -1.0])
    axis = np.cross(y, u)
    sin_a = float(np.linalg.norm(axis))
    axis = axis / sin_a
    K = np.array(
        [
            [0.0, -axis[2], axis[1]],
            [axis[2], 0.0, -axis[0]],
            [-axis[1], axis[0], 0.0],
        ]
    )
    return np.eye(3) + sin_a * K + (1.0 - cos_a) * (K @ K)


def _rotate_y(angle_rad: float) -> np.ndarray:
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


# Change of convention from Mitsuba's envmap frame (pole = +Y, u = atan2(x, -z))
# to Blender's equirectangular Environment Texture frame (pole = +Z). Maps
# Mitsuba-local +Y -> +Z (fixes the elevation/up axis); the X/Z columns align the
# azimuth seam so the same .exr texel is sampled for a given world direction.
# Verified by rendering a mirror + diffuse sphere against the Mitsuba reference.
_MITSUBA_TO_BLENDER_ENV = np.array(
    [
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ]
)


def _envmap_rotation_euler(rotation_deg: float, up):
    """Euler (XYZ) for the world-shader Mapping node so Blender's envmap matches
    Mitsuba's ``to_world = align_y_to(up) @ rotate_y(rotation)``.

    The Mapping node rotates the world lookup direction ``d``; we want Blender to
    sample the texel Mitsuba samples, i.e. ``blender_conv(M·d) = mitsuba_conv(R^T·d)``
    with ``R = align_y_to(up) @ rotate_y(rotation)``, giving ``M = C · R^T`` where
    ``C`` is :data:`_MITSUBA_TO_BLENDER_ENV`.
    """
    up_arr = np.asarray(up, dtype=float)
    r = _align_y_to(up_arr) @ _rotate_y(np.radians(float(rotation_deg)))
    m = _MITSUBA_TO_BLENDER_ENV @ r.T
    return mathutils.Matrix(m.tolist()).to_euler("XYZ")


class _SceneMixin:
    def _setup_facet_id_mode(self):
        """Replace every mesh object's materials with flat facet-ID shaders.

        For each ``MESH`` object in the scene:

        1. A ``FLOAT_COLOR`` / ``CORNER``-domain color attribute named
           ``_hakowan_facet_id`` is created on the mesh data block (or
           recreated if it already exists).
        2. Every loop corner of each polygon is set to the linear-float RGB
           encoding of that polygon's zero-based index::

               R = ((fid >> 16) & 0xFF) / 255.0
               G = ((fid >>  8) & 0xFF) / 255.0
               B = ( fid        & 0xFF) / 255.0

        3. All existing materials are replaced by a single ``ShaderNodeEmission``
           material that reads the attribute through ``ShaderNodeAttribute``
           (``attribute_type = "GEOMETRY"``), so lighting has no effect on the
           output color.

        Values are stored as linear floats so that when rendered with the
        ``"Raw"`` view transform the 8-bit PNG channel values equal the
        original byte components of the face index, allowing lossless
        round-trip recovery via ``fid = (R << 16) | (G << 8) | B``.
        """
        for obj in bpy.context.scene.objects:
            if obj.type != "MESH":
                continue
            mesh = obj.data
            if len(mesh.polygons) == 0:
                continue

            # Build a CORNER-domain color attribute (one color per loop index).
            attr_name = "_hakowan_facet_id"
            if attr_name in mesh.color_attributes:
                mesh.color_attributes.remove(mesh.color_attributes[attr_name])
            color_attr = mesh.color_attributes.new(
                name=attr_name, type="FLOAT_COLOR", domain="CORNER"
            )

            for poly in mesh.polygons:
                fid = poly.index
                r = ((fid >> 16) & 0xFF) / 255.0
                g = ((fid >> 8) & 0xFF) / 255.0
                b = (fid & 0xFF) / 255.0
                for loop_idx in range(
                    poly.loop_start, poly.loop_start + poly.loop_total
                ):
                    color_attr.data[loop_idx].color = (r, g, b, 1.0)

            # Flat Emission shader — reads the attribute color, ignores lighting.
            mat = bpy.data.materials.new(name=f"_hakowan_facet_id_{obj.name}")
            _ensure_nodes(mat)
            ntree = mat.node_tree
            ntree.nodes.clear()

            out_node = ntree.nodes.new(type="ShaderNodeOutputMaterial")
            emit_node = ntree.nodes.new(type="ShaderNodeEmission")
            emit_node.inputs["Strength"].default_value = 1.0
            attr_node = ntree.nodes.new(type="ShaderNodeAttribute")
            attr_node.attribute_name = attr_name
            attr_node.attribute_type = "GEOMETRY"

            ntree.links.new(attr_node.outputs["Color"], emit_node.inputs["Color"])
            ntree.links.new(emit_node.outputs["Emission"], out_node.inputs["Surface"])

            obj.data.materials.clear()
            obj.data.materials.append(mat)

    @contextmanager
    def _lossless_render_state(self):
        """Temporarily force deterministic, lossless rasterisation.

        Discrete integer-ID passes (:attr:`RenderPass.discrete`) encode data in
        exact pixel values, so they must render without any process that
        perturbs those values.  This context manager disables them all and
        restores every touched setting on exit:

        - **Engine**: ``BLENDER_EEVEE`` — deterministic rasterisation, no
          path-tracing noise.
        - **TAA samples**: 1 — disables temporal anti-aliasing / blending.
        - **Pixel filter** (``filter_size``): 0.0 — no Gaussian spread across
          pixel boundaries.
        - **View transform**: ``"Raw"`` — bypasses all gamma and tone-mapping
          so pixel channel values equal the stored linear float values.
        - **Dither intensity**: 0.0 — prevents ±1 byte noise on 8-bit output.

        Keeping this state in one place means any future discrete pass renders
        losslessly by construction — the bug class (e.g. dithering corrupting
        IDs) cannot silently return.
        """
        scene = bpy.context.scene
        r = scene.render
        vs = scene.view_settings
        saved = (
            r.engine,
            r.filter_size,
            r.dither_intensity,
            vs.view_transform,
            scene.eevee.taa_render_samples,
        )
        r.engine = "BLENDER_EEVEE"
        scene.eevee.taa_render_samples = 1
        r.filter_size = 0.0
        vs.view_transform = "Raw"
        r.dither_intensity = 0.0
        try:
            yield
        finally:
            (
                r.engine,
                r.filter_size,
                r.dither_intensity,
                vs.view_transform,
                scene.eevee.taa_render_samples,
            ) = saved

    def _render_facet_id_pass(self, filename: Path):
        """Perform a second Blender render that writes per-facet ID colors.

        Called automatically by :meth:`render` when ``config.facet_id`` is
        ``True``, *after* the main render has completed.

        The output file is placed next to *filename* with a ``_facet_id``
        suffix, e.g. ``bust.png`` → ``bust_facet_id.png``.

        ``facet_id`` is a discrete (integer-ID) pass, so the render runs inside
        :meth:`_lossless_render_state` — the lossless settings are a property of
        :attr:`RenderPass.discrete`, not hardcoded here.  The compositor is also
        disconnected so the main render's albedo/depth/normal file-output nodes
        are not re-triggered by this second render.

        Args:
            filename: Main output image path used to derive the facet-ID
                output path (``<stem>_facet_id<ext>``).
        """
        scene = bpy.context.scene

        # Override materials with flat facet-ID emission shaders.
        self._setup_facet_id_mode()

        facet_id_path = aov_path(filename, FACET_ID)
        scene.render.filepath = str(facet_id_path.resolve())

        # Disconnect the compositor so the main render's albedo/depth/normal
        # file-output nodes are not re-triggered by this second render.
        prev_compositor = scene.compositing_node_group
        scene.compositing_node_group = None
        try:
            logger.info("Rendering facet-ID pass...")
            # Lossless render iff the pass is discrete (always true for facet_id).
            ctx = self._lossless_render_state() if FACET_ID.discrete else nullcontext()
            with ctx, manage_native_output(logger, prefix="blender"):
                bpy.ops.render.render(write_still=True)
            logger.info(f"Facet-ID pass saved to {facet_id_path}")
        finally:
            scene.compositing_node_group = prev_compositor

    def _setup_camera(self, config: Config):
        """Setup Blender camera from config.

        Args:
            config: Rendering configuration.
        """
        from ...setup.sensor import Orthographic, ThinLens

        # Create camera
        camera_data = bpy.data.cameras.new(name="Camera")
        camera_obj = bpy.data.objects.new("Camera", camera_data)
        bpy.context.collection.objects.link(camera_obj)
        bpy.context.scene.camera = camera_obj

        sensor = config.sensor
        location = np.asarray(sensor.location, dtype=float)
        target = np.asarray(getattr(sensor, "target", [0.0, 0.0, 0.0]), dtype=float)
        up = np.asarray(getattr(sensor, "up", [0.0, 1.0, 0.0]), dtype=float)
        camera_obj.location = mathutils.Vector(location)

        # Build the orientation from an explicit look-at basis so the sensor's
        # ``up`` vector is honored (Blender's to_track_quat only takes an up-axis
        # hint and silently ignores arbitrary roll, e.g. for z-up scenes).
        # Blender cameras look down -Z with +Y up and +X right.
        z_axis = location - target  # camera +Z points away from the target
        nz = np.linalg.norm(z_axis)
        z_axis = z_axis / nz if nz > 1e-12 else np.array([0.0, 0.0, 1.0])
        x_axis = np.cross(up, z_axis)
        nx = np.linalg.norm(x_axis)
        if nx < 1e-9:
            # up is (anti)parallel to the view direction; pick any orthogonal axis.
            fallback = (
                np.array([1.0, 0.0, 0.0])
                if abs(z_axis[0]) < 0.9
                else np.array([0.0, 1.0, 0.0])
            )
            x_axis = np.cross(fallback, z_axis)
            nx = np.linalg.norm(x_axis)
        x_axis = x_axis / nx
        y_axis = np.cross(z_axis, x_axis)
        rot = mathutils.Matrix(
            (
                (x_axis[0], y_axis[0], z_axis[0]),
                (x_axis[1], y_axis[1], z_axis[1]),
                (x_axis[2], y_axis[2], z_axis[2]),
            )
        )
        camera_obj.rotation_euler = rot.to_euler()

        # Clipping planes.
        camera_data.clip_start = float(sensor.near_clip)
        camera_data.clip_end = float(sensor.far_clip)

        width = config.film.width
        height = config.film.height

        if isinstance(sensor, Orthographic):
            camera_data.type = "ORTHO"
            camera_data.ortho_scale = float(sensor.scale)
        else:
            # Perspective / ThinLens.
            camera_data.type = "PERSP"
            camera_data.lens_unit = "FOV"
            fov = getattr(sensor, "fov", 28.8415)
            fov_axis = getattr(sensor, "fov_axis", "smaller")
            fit = self._resolve_sensor_fit(
                cast(Literal["x", "y", "diagonal", "smaller", "larger"], fov_axis),
                width,
                height,
            )
            if fit is None:
                # Blender has no diagonal fit; AUTO applies the angle to the
                # larger dimension as an approximation.
                logger.debug(
                    f"Blender backend: fov_axis '{fov_axis}' not directly "
                    "supported; approximating with AUTO (larger axis)."
                )
                camera_data.sensor_fit = "AUTO"
            else:
                camera_data.sensor_fit = fit
            camera_data.angle = np.radians(fov)

            if isinstance(sensor, ThinLens):
                # Depth of field. Mitsuba's ``aperture_radius`` is a world-space
                # lens radius while Blender models DOF via an f-stop, so this is a
                # best-effort mapping: larger aperture -> smaller f-stop -> more
                # blur (radius 0.1 -> f/2.8).
                camera_data.dof.use_dof = True
                focus = float(sensor.focus_distance)
                if focus <= 0.0:
                    focus = float(np.linalg.norm(location - target))
                camera_data.dof.focus_distance = focus
                radius = max(float(sensor.aperture_radius), 1e-4)
                camera_data.dof.aperture_fstop = 0.28 / radius

        logger.debug(f"Camera set at {location}, target {target}, up {up}")

    @staticmethod
    def _resolve_sensor_fit(
        fov_axis: Literal["x", "y", "diagonal", "smaller", "larger"],
        width: int,
        height: int,
    ) -> str | None:
        """Map a hakowan ``fov_axis`` to a Blender camera ``sensor_fit``.

        Returns ``"HORIZONTAL"`` / ``"VERTICAL"``, or ``None`` for axes Blender
        cannot express directly (``"diagonal"`` or unknown values).
        """
        if fov_axis == "x":
            return "HORIZONTAL"
        if fov_axis == "y":
            return "VERTICAL"
        if fov_axis == "smaller":
            return "HORIZONTAL" if width <= height else "VERTICAL"
        if fov_axis == "larger":
            return "HORIZONTAL" if width >= height else "VERTICAL"
        return None

    def _setup_lighting(self, config: Config):
        """Setup Blender lighting from config."""
        from ...setup.emitter import Directional, Envmap, Point

        if not config.emitters:
            logger.debug("No emitters configured")
            return

        # Process emitters from config
        for i, emitter in enumerate(config.emitters):
            if isinstance(emitter, Envmap):
                self._setup_environment_light(emitter)
            elif isinstance(emitter, Point):
                self._setup_point_light(emitter, i)
            elif isinstance(emitter, Directional):
                self._setup_directional_light(emitter, i)
            else:
                logger.warning(
                    f"Emitter type {type(emitter)} not supported in Blender backend"
                )

    def _setup_environment_light(self, envmap):
        """Setup environment lighting using world shader.

        Args:
            envmap: Envmap emitter configuration.
        """
        world = bpy.context.scene.world
        if world is None:
            world = bpy.data.worlds.new("World")
            bpy.context.scene.world = world
        _ensure_nodes(world)
        nodes = world.node_tree.nodes
        links = world.node_tree.links

        # Clear default nodes
        nodes.clear()

        # Create Environment Texture node
        env_tex = nodes.new(type="ShaderNodeTexEnvironment")
        env_tex.location = (-300, 300)

        # Load environment map image
        if envmap.filename.exists():
            env_tex.image = bpy.data.images.load(str(envmap.filename))
            logger.info(f"Loaded environment map: {envmap.filename}")
        else:
            logger.warning(f"Environment map not found: {envmap.filename}")

        # Create Background shader
        background = nodes.new(type="ShaderNodeBackground")
        background.location = (0, 300)
        background.inputs["Strength"].default_value = envmap.scale

        # Create Mapping node for rotation
        mapping = nodes.new(type="ShaderNodeMapping")
        mapping.location = (-600, 300)

        # Match Mitsuba's envmap orientation. Mitsuba samples the equirect map in
        # a local frame (Y-up pole, u = atan2(x, -z)) rotated to world by
        # ``align_y_to(up) @ rotate_y(rotation)``. We rotate the world lookup
        # direction by the same transform, pre-composed with the fixed change of
        # convention into Blender's equirect frame (see _envmap_rotation_euler).
        # This also supports arbitrary ``up`` vectors (not just axis-aligned).
        euler = _envmap_rotation_euler(envmap.rotation, envmap.up)
        mapping.inputs["Rotation"].default_value = (euler.x, euler.y, euler.z)

        # Create Texture Coordinate node
        tex_coord = nodes.new(type="ShaderNodeTexCoord")
        tex_coord.location = (-900, 300)

        # Create World Output node
        world_output = nodes.new(type="ShaderNodeOutputWorld")
        world_output.location = (300, 300)

        # Connect nodes
        links.new(tex_coord.outputs["Generated"], mapping.inputs["Vector"])
        links.new(mapping.outputs["Vector"], env_tex.inputs["Vector"])
        links.new(env_tex.outputs["Color"], background.inputs["Color"])
        links.new(background.outputs["Background"], world_output.inputs["Surface"])

        logger.debug(
            f"Environment light configured with scale={envmap.scale}, rotation={envmap.rotation}°"
        )

    def _setup_point_light(self, point_light, index: int):
        """Setup a point light source.

        Args:
            point_light: Point emitter configuration.
            index: Light index for naming.
        """
        light_data = bpy.data.lights.new(name=f"Point_{index:03d}", type="POINT")

        # Set intensity and color.
        from ...common.to_color import to_color

        if point_light.color is not None:
            color = to_color(point_light.color)
            light_data.color = (float(color.red), float(color.green), float(color.blue))
            light_data.energy = float(point_light.intensity)
        elif isinstance(point_light.intensity, (int, float)):
            light_data.energy = float(point_light.intensity)
        else:
            color = to_color(point_light.intensity)
            light_data.color = (float(color.red), float(color.green), float(color.blue))
            light_data.energy = max(
                float(color.red), float(color.green), float(color.blue), 1.0
            )

        # Create light object
        light_obj = bpy.data.objects.new(f"Point_{index:03d}", light_data)
        bpy.context.collection.objects.link(light_obj)

        # Set position
        light_obj.location = point_light.position

        logger.debug(f"Point light {index} added at {point_light.position}")

    def _setup_directional_light(self, directional, index: int):
        """Setup a Blender sun light from a world-space ray direction."""
        from ...common.to_color import to_color

        light_data = bpy.data.lights.new(name=f"Directional_{index:03d}", type="SUN")
        light_data.energy = float(directional.intensity)
        color = to_color(directional.color)
        light_data.color = (float(color.red), float(color.green), float(color.blue))
        light_obj = bpy.data.objects.new(f"Directional_{index:03d}", light_data)
        bpy.context.collection.objects.link(light_obj)
        direction = mathutils.Vector(directional.direction)
        light_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        logger.debug(f"Directional light {index} added along {tuple(direction)}")

    def _setup_render_settings(
        self,
        config: Config,
        engine: str = "CYCLES",
        environment_visible: bool = False,
    ):
        """Configure Blender render settings for the *main* render pass.

        Sets resolution, render engine, sample count, output format, and
        background transparency.  These settings apply to the main image render
        only; the facet-ID pass manages its own settings inside
        :meth:`_render_facet_id_pass`.

        Args:
            config: Rendering configuration (film size, sampler, etc.).
            engine: Blender render engine — ``"CYCLES"`` (default) or
                ``"BLENDER_EEVEE"``.
            environment_visible: Keep the world background opaque when true;
                otherwise render it transparently while retaining its lighting.
        """
        scene = bpy.context.scene

        # Resolution
        scene.render.resolution_x = config.film.width
        scene.render.resolution_y = config.film.height
        scene.render.resolution_percentage = 100

        # Render engine
        scene.render.engine = engine

        # Samples
        if engine == "CYCLES":
            # Start with native shading for each render. Rough glass can opt in to OSL.
            scene.cycles.shading_system = False
            scene.cycles.samples = config.sampler.sample_count
            scene.cycles.max_bounces = 32
            scene.cycles.transparent_max_bounces = 32
            scene.cycles.transmission_bounces = 32
            # Render hair Curves as rounded 3D strand primitives (not flat
            # camera-facing ribbons) and add a couple of subdivisions so curly
            # fur strands read as smooth curves rather than faceted polylines.
            scene.render.hair_type = "STRAND"
            scene.render.hair_subdiv = 2
        elif engine == "BLENDER_EEVEE":
            scene.eevee.taa_render_samples = config.sampler.sample_count

        # Color management: use the "Standard" view transform (plain sRGB display
        # encode, no tone curve). Blender 4+/5 defaults to AgX, whose filmic
        # tone-mapping shifts every color so rendered albedo no longer matches
        # the user-specified color. "Standard" reproduces the input colors and
        # matches the Mitsuba backend (which does not tone-map).
        scene.view_settings.view_transform = "Standard"
        scene.view_settings.look = "None"
        scene.view_settings.exposure = 0.0
        scene.view_settings.gamma = 1.0

        # File format. PNG is the default LDR intermediate; render() overrides
        # this to OPEN_EXR when the user requested an .exr output. Non-PNG LDR
        # formats (.webp/.jpg/...) are produced by re-encoding this PNG.
        scene.render.image_settings.file_format = "PNG"
        scene.render.image_settings.color_mode = "RGBA"

        # Environment visibility controls film transparency.
        scene.render.film_transparent = not environment_visible

        logger.debug(
            f"Render settings: {scene.render.resolution_x}x{scene.render.resolution_y}, blender_engine={engine}"
        )

    def _setup_compositor_passes(
        self, config: Config, filename: Path
    ) -> list[tuple[str, Path]]:
        """Set up compositor nodes for albedo, depth, and normal passes.

        Enables the relevant view layer passes and routes each through a
        File Output node.  Returns a list of (temp_path, final_path) pairs
        that must be renamed after the render completes (Blender appends a
        4-digit frame number to File Output paths).

        Args:
            config: Rendering configuration.
            filename: Main output image path (used to derive pass filenames).

        Returns:
            List of (temp_path, final_path) rename pairs.
        """
        renames: list[tuple[str, Path]] = []
        if not (config.albedo or config.depth or config.normal):
            return renames

        scene = bpy.context.scene

        # Enable passes on the view layer first so the Render Layers
        # node exposes the right output sockets when added below.
        view_layer = scene.view_layers[0]
        if config.albedo:
            # Metals (Metallic=1) emit no diffuse color, so the base color shows
            # up only in the Glossy Color pass. Enable both and sum them below so
            # albedo is correct for conductors and dielectrics alike.
            view_layer.use_pass_diffuse_color = True
            view_layer.use_pass_glossy_color = True
        if config.depth:
            view_layer.use_pass_z = True
        if config.normal:
            view_layer.use_pass_normal = True

        # Blender 5.0: compositor node tree is now an independent data block.
        # Create it via bpy.data.node_groups and assign to scene.compositing_node_group.
        tree = bpy.data.node_groups.new("hakowan_compositor", "CompositorNodeTree")
        scene.compositing_node_group = tree
        nodes = tree.nodes
        links = tree.links

        rl_node = nodes.new(type="CompositorNodeRLayers")
        rl_node.location = (-400, 200)

        # Blender 5.0: CompositorNodeComposite was removed; use NodeGroupOutput
        # with an interface socket for the main image output.
        output = nodes.new(type="NodeGroupOutput")
        output.location = (400, 200)
        tree.interface.new_socket(
            name="Image", in_out="OUTPUT", socket_type="NodeSocketColor"
        )
        links.new(rl_node.outputs["Image"], output.inputs["Image"])

        stem = filename.stem
        suffix = filename.suffix.lower()

        # ``filename`` here is the native render intermediate, so its suffix is
        # .png (LDR) or .exr (HDR); other formats are produced by re-encoding
        # the PNG sidecars afterwards (see BlenderBackend._finalize_outputs).
        fmt_map = {".exr": "OPEN_EXR", ".png": "PNG"}
        file_format = fmt_map.get(suffix, "PNG")

        y = -100

        # '//' resolves to filename.parent because we saved a temp .blend there
        # in render() before calling this method.

        if config.albedo:
            # Albedo = Diffuse Color + Glossy Color. Dielectrics carry their base
            # color in Diffuse Color; metals carry it in Glossy Color. Summing the
            # two (one is ~black in each case) yields a correct albedo for both.
            # Color sockets feed a VectorMath ADD (treated component-wise).
            add_albedo = nodes.new(type="ShaderNodeVectorMath")
            add_albedo.operation = "ADD"
            add_albedo.location = (0, y)
            # Blender 5.0: "DiffCol" renamed to "Diffuse Color".
            links.new(rl_node.outputs["Diffuse Color"], add_albedo.inputs[0])
            links.new(rl_node.outputs["Glossy Color"], add_albedo.inputs[1])

            fo = nodes.new(type="CompositorNodeOutputFile")
            # Use '//' so Blender resolves to output_dir (the temp .blend location).
            # Clear file_name to avoid a spurious prefix in the output path.
            fo.directory = "//"
            fo.file_name = ""
            # Blender 5.0: media_type must be set to "IMAGE" before file_format.
            fo.format.media_type = "IMAGE"
            fo.format.file_format = file_format
            fo.format.color_mode = "RGB"
            fo.file_output_items.new("RGBA", stem + "_albedo")
            fo.location = (400, y)
            links.new(add_albedo.outputs["Vector"], fo.inputs[0])
            pass_name = f"{stem}_albedo{suffix}"
            renames.append((pass_name, filename.with_name(pass_name)))
            y -= 200

        if config.depth:
            # Write the *raw* camera-space Z together with the foreground alpha as
            # a float EXR sidecar. Normalizing here (CompositorNodeNormalize) would
            # span the whole frame, and the far-clip background dominates the range
            # and crushes the object's depth contrast. Instead the alpha mask lets
            # _postprocess_depth() normalize over foreground pixels only (and paint
            # the background a flat color). Always EXR, regardless of ``file_format``,
            # so the linear depth survives intact for that step.
            set_alpha = nodes.new(type="CompositorNodeSetAlpha")
            set_alpha.location = (0, y)
            links.new(rl_node.outputs["Depth"], set_alpha.inputs["Image"])
            links.new(rl_node.outputs["Alpha"], set_alpha.inputs["Alpha"])
            fo = nodes.new(type="CompositorNodeOutputFile")
            fo.directory = "//"
            fo.file_name = ""
            fo.format.media_type = "IMAGE"
            fo.format.file_format = "OPEN_EXR"
            fo.format.color_mode = "RGBA"
            fo.format.color_depth = "32"
            fo.file_output_items.new("RGBA", stem + "_depth_raw")
            fo.location = (400, y)
            links.new(set_alpha.outputs["Image"], fo.inputs[0])
            # Not added to ``renames``: the raw EXR is consumed (and removed) by
            # BlenderBackend._postprocess_depth, which writes the final sidecar.
            y -= 200

        if config.normal:
            # Remap world-space normals from [-1, 1] to [0, 1]: out = N * 0.5 + 0.5
            # CompositorNodeColorBalance was redesigned in Blender 5.0 (LGG mode removed).
            # Use VectorMath nodes instead since the Normal pass is a Vector type.
            mul_node = nodes.new(type="ShaderNodeVectorMath")
            mul_node.operation = "MULTIPLY"
            mul_node.inputs[1].default_value = (0.5, 0.5, 0.5)
            mul_node.location = (-200, y)
            links.new(rl_node.outputs["Normal"], mul_node.inputs[0])
            add_node = nodes.new(type="ShaderNodeVectorMath")
            add_node.operation = "ADD"
            add_node.inputs[1].default_value = (0.5, 0.5, 0.5)
            add_node.location = (0, y)
            links.new(mul_node.outputs["Vector"], add_node.inputs[0])
            fo = nodes.new(type="CompositorNodeOutputFile")
            fo.directory = "//"
            fo.file_name = ""
            fo.format.media_type = "IMAGE"
            fo.format.file_format = file_format
            fo.format.color_mode = "RGB"
            fo.file_output_items.new("RGBA", stem + "_normal")
            fo.location = (400, y)
            links.new(add_node.outputs["Vector"], fo.inputs[0])
            pass_name = f"{stem}_normal{suffix}"
            renames.append((pass_name, filename.with_name(pass_name)))
            y -= 200

        return renames

    def _save_blend_file(self, filepath: Path):
        """Save the current Blender scene to a .blend file for debugging.

        Args:
            filepath: Path to save the .blend file.
        """
        # Ensure parent directory exists
        filepath.parent.mkdir(parents=True, exist_ok=True)

        # Save the file
        bpy.ops.wm.save_as_mainfile(filepath=str(filepath))
        logger.info(f"Blender scene saved to {filepath} for debugging")
