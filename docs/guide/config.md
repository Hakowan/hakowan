# Configuration

The configuration class defines a number of scene-related settings that mapped directly from Mitsuba.

* `sensor`: Camera-related settings.
* `film`: The output image format.
* `sampler`: Sampler settings.
* `emitters`: An array of light settings.
* `integrator`: Settings for different rendering techniques.


For reproducible figures, prefer the declarative [Figure scene settings](figure.md)
for camera, lighting, environment, resolution, background, passes, and sampler
seed. `Config` remains useful for invocation-specific overrides. Passing
`config=` to `hkw.render()` overrides the Figure scene settings.

The configuration object provides a number of handy functions for commonly used configurations. For
example, the default scene using Y axis as the up direction. To change the up direction:

```py
config = hkw.config()

config.z_up()  # Change the up direction to +Z axis.
config.z_down()  # Change the up direction to -Z axis.
config.y_up()  # Change the up direction to +Y axis.
config.y_down()  # Change the up direction to -Y axis.
```

## Render passes

In addition to the main rendered image, Hakowan can produce auxiliary render
passes (AOVs). Enable them with the convenience boolean properties, or assign
the whole `render_passes` set at once:

```py
config = hkw.config()

config.albedo = True  # diffuse color without shading
config.depth = True  # normalized depth buffer
config.normal = True  # shading normals, remapped to [0, 1]
config.facet_id = True  # per-face index encoded as RGB (Blender only)

# Bulk form: replaces the entire set, validated against the known passes.
config.render_passes = {"albedo", "depth", "normal"}
```

Assigning an unknown pass name raises `ValueError`. Each enabled pass is written
to a sidecar file next to the main output, named `<stem>_<pass><ext>` (e.g.
`out.png` → `out_albedo.png`). The object returned by `hkw.render()` — a
`RenderResult` — reports exactly which files were produced via its `.outputs`
manifest.

Backend support differs:

| Pass | Mitsuba | Blender | WebGL |
|------|:------:|:------:|:-----:|
| `albedo`   | file | file | viewer |
| `depth`    | file | file | viewer |
| `normal`   | file | file | viewer |
| `facet_id` | —    | file | —      |

*file* = written as a sidecar image; *viewer* = available as a live toggle in
the interactive WebGL viewer (no file is written); *—* = not supported.
Requesting a pass the chosen backend does not support logs a warning and is
otherwise ignored.

The `facet_id` pass is Blender-only. It performs a second, lossless render in
which every pixel holds its face index packed into RGB
(`fid = (R << 16) | (G << 8) | B`), with anti-aliasing, pixel filtering, and
dithering disabled so the index decodes exactly. Background pixels have
`A = 0`, and it supports up to 2²⁴ − 1 ≈ 16.7 M faces.

## Output background

`Config.background` accepts `"auto"`, `"light"`, `"dark"`, `"black"`, `"white"`, `"transparent"`, or `None`
(no background override). WebGL's `"transparent"` mode preserves alpha in the
viewer and saved beauty-pass PNGs; `None` selects WebGL's `"auto"` default, which
follows the system light/dark theme and updates live. Explicit modes stay fixed.
Raster backends treat `"auto"` and `"transparent"` like `None`, preserving rendered alpha.
`"white"` is solid opaque white; unlike WebGL's `"light"` setting, it has no gradient.

## Sensor settings

Sensors define camera settings. All sensors support the following settings:

| Setting | Type | Description |
|---------|------|-------------|
| `location` | `NDArray` | The camera location. (default: `[0, 0, 5]`) |
| `target` | `NDArray` | The look-at location. (default: `[0, 0, 0]`) |
| `up` | `NDArray` | The up direction. (default: `[0, 1, 0]`) |
| `near_clip` | `float` | The near clipping plane (default: `1e-2`) |
| `far_clip` | `float` | The far clipping plane (default: `1e4`) |

Note that `location` and `target` are location after applying global transformation that put the
bounding box of the scene within a unit sphere centered at the origin.
Typically, only `location` needs to be changed based on need.

### Perspective sensor

The perspective sensor models a traditional pinhole camera. It supports the following attributes.

| Setting | Type | Description |
|---------|------|-------------|
| `fov` | `float` | The field of view in degrees. (default: 28.8415) |
| `fov_axis` | `str` | The field-of-view axis (default: `smaller`) |

```py
config.sensor = hkw.setup.sensor.Perspective(fov=30)
```

### Orthographic sensor

The orthographic sensor uses orthographic projection and does not produce a
foreshortening effect.

```py
config.sensor = hkw.setup.sensor.Orthographic()
```

See the [Incremental Potential Contact](../examples/ipc.md) example for usage of the orthographic
sensor.

### Thin lens sensor

This sensor models the thin lens camera model which allows rendering with a specific depth of field.

| Setting | Type | Description |
|---------|------|-------------|
| `aperture_radius` | `float` | The aperture radius. (default: 0.1) |
| `focus_distance` | `float` | The focus distance. (default: 0.0) |

## Film settings

Film settings provide output image specification.

| Setting | Type | Description |
|---------|------|-------------|
| `width` | `int` | The output image width (default: 1024) |
| `height` | `int` | The output image height (default: 800) |
| `file_format` | `str` | The output image file format (default: `openexr`) |
| `pixel_format` | `str` | The output image pixel format (default: `rgba`) |
| `component_format` | `str` | The output image component format (default: `float16`) |
| `crop_offset` | `NDArray` | The top left corner of the crop region (default: `None`) |
| `crop_size` | `NDArray` | The size of the crop region (default: `None`) |

`crop_offset` and `crop_size` together define the crop region. Setting either to
`None` indicates no cropping. `file_format`, `pixel_format`, and
`component_format` are for expert use only.

```py
# Generate 4K rendering.
config.film.width = 3840
config.film.height = 2160
```

## Sampler

Sampler defines the sample strategy used for rendering. It supports the following parameters:

| Setting | Type | Description |
|---------|------|-------------|
| `sample_count` | `int` | Number of samples per pixel (default: 256) |
| `seed` | `int` | Random number seed (default: 0) |

Note that sampler settings typically do not need to be changed unless the rendered image is too noisy.

```py
config.sampler.sample_count = 128  # Reduce sample count
```

## Emitter settings

Emitters represent the light sources in the scene. Their settings directly influence the shading
and shadows in the scene. Multiple emitters can be used at the same time.

### Point emitter

A point emitter radiates from a world-space position.
When `color` is supplied, `intensity` must be a finite non-negative number.
Positions must contain three finite coordinates.

```py
l = hkw.setup.emitter.Point(position=[0, 0, 5], color="#ffe4b5", intensity=20)
config.emitters.append(l)
```

### Directional emitter

A directional emitter produces parallel rays traveling along `direction`.
`direction` must be a finite non-zero vector and `intensity` must be finite and
non-negative.

```py
l = hkw.setup.emitter.Directional(direction=[0, 0, -1], color="white", intensity=2)
config.emitters.append(l)
```

### Environment emitter

A environment emitter defines [image-based lighting](https://en.wikipedia.org/wiki/Image-based_lighting) (IBL).
It is the preferred emitter setting in Hakowan. By default, we use "At the Window" environment map
from [Bernhard Vogl](https://dativ.at/lightprobes/) (free for non-commercial usage).

```py
l = hkw.setup.emitter.Envmap(filename="envmap.exr")
config.emitters.append(l)
```

### Generate a studio environment map

`hkw.studio_envmap()` generates a Radiance HDR equirectangular map from a user-defined background gradient and softbox layout. It returns a regular `Envmap`, so both Mitsuba and Blender can use it. The generated file is not overwritten unless `overwrite=True` is passed.

```py
studio = hkw.studio_envmap(
    "studio.hdr",
    background_color="#b8d7ef",
    horizon_color="#edf6ff",
    softbox_color="white",
    softbox_intensity=8.0,
    softbox_positions=((0.18, 0.40), (0.78, 0.56), (0.50, 0.20)),
    softbox_size=(0.14, 0.30),
    resolution=(512, 256),
)
config.emitters = [studio]  # replace the default museum environment
config.environment_visible = True  # show the map behind transparent objects
```

Colors are sRGB inputs; softbox intensity is linear HDR radiance added to the environment. Softbox positions and sizes are fractions of the equirectangular map, with `u` wrapping horizontally. Increase `resolution` for more detailed reflections or add/move/resize softboxes to shape highlights.

## Integrator settings

Integrator settings defines the render technique used.

| Setting | Type | Description |
|---------|------|-------------|
| `hide_emitters` | `bool` | Whether to render emitters (default: `False`) |

### Path integrator

The `Path` integrator mirrors the [Mitsuba's `Path` integrator](https://mitsuba.readthedocs.io/en/stable/src/generated/plugins_integrators.html#path-tracer-path). It is the default integrator used in Hakowan.

### AOV integrator

The `AOV` integrator mirrors the [Mitsuba's `AOV`
integrator](https://mitsuba.readthedocs.io/en/stable/src/generated/plugins_integrators.html#arbitrary-output-variables-integrator-aov).
It is useful for visualizing specific attribute without shading.

### VolPath integrator

The `VolPath` integrator mirrors the [Mitsuba's `VolPath` integrator](https://mitsuba.readthedocs.io/en/stable/src/generated/plugins_integrators.html#volumetric-path-tracer-volpath).
It is useful for rendering scene with volumetric elements (e.g. with
[Dielectric][hakowan.grammar.channel.material.material.Dielectric] material).
