# Command line

Hakowan provides a convenient `hkw` command to streamline common visualization tasks.
Use it to render an image, create an interactive viewer, or inspect a mesh:

```sh
hkw render mesh.obj
hkw view mesh.obj
hkw inspect mesh.obj
```

Run `hkw --help` for the available actions. Each action has its own help:

```sh
hkw render --help
hkw view --help
hkw inspect --help
```

## Render an image

`hkw render` uses Mitsuba by default if installed, otherwise Blender. Use
`--backend mitsuba` or `--backend blender` to choose explicitly; the requested
backend must be installed. Use `hkw view` for an interactive WebGL viewer. The
still image defaults to the input filename with a `.png` extension; use `-o`
to choose another path.

```sh
hkw render mesh.ply -o mesh.png --resolution 1600 1200
hkw render mesh.ply --material temperature
hkw render mesh.ply --wireframe --wire-thickness 1
hkw render mesh.ply --backend blender --samples 512 --serialize -o mesh.png
```

Mitsuba uses the Mitchell reconstruction filter by default, balancing sharpness
with ringing while avoiding the softer Gaussian default.

`--samples COUNT` sets samples per pixel for a still image or each turntable
frame. The count must be a positive integer; the default is 256.

For still renders, `--serialize` saves the scene alongside the output: `.yaml`
for Mitsuba or `.blend` for Blender.

### Studio lighting

`hkw render` uses the museum environment by default. To use the generated cool
studio environment with softboxes instead, select `--lighting studio`:

```sh
hkw render mesh.obj --material solidglass --lighting studio -o studio.png
```

Studio lighting works with Mitsuba and Blender, including turntables, and leaves
the background transparent. For still renders with `--serialize`, keep the
generated `<stem>.studio.hdr` beside the saved scene. For custom colors and
softbox settings, use the [Python API](config.md#generate-a-studio-environment-map).

`--facet-id` requests a per-facet color image and selects Blender. It reports an
error if Blender is unavailable or if `--backend mitsuba` was requested.

### Material presets

Use `--material thinglass` for a thin sheet, `--material solidglass` for smooth
solid glass, or `--material roughglass` for frosted glass. `--material glass`
is an alias for `thinglass`. All four are clear by default. Use `--color` for
an optional tint and `--two-sided` to show back faces in the WebGL viewer.
In WebGL, the tint affects diffuse reflection as well as transmission; see the
[material guide](material.md#dielectric-material) for backend differences.

`--material texture` imports the scene's image materials, including
`KHR_materials_pbrSpecularGlossiness` diffuse textures. Decoded images are written
to temporary PNGs; external source textures are not modified, including JPEGs.

## Create an interactive viewer

`hkw view` uses WebGL to create an interactive HTML viewer. By default, it
writes the viewer to a temporary `.html` file and opens it. Pass `-o` to keep a
viewer at a chosen path, or `--no-open` to save it as the input filename with a
`.html` extension. `--turn-table` instead saves an animated GIF; WebGL
turn-table capture requires `hakowan[observe]` and Playwright Chromium.
The frame count must be a non-negative integer: `--turn-table 0` disables animation,
and positive counts render that many frames. Negative counts produce a usage error.

```sh
hkw view mesh.obj -o viewer.html
hkw view mesh.obj --z-up --wireframe
```

Use `--no-open` to save the viewer without opening it automatically.

## Compare meshes

Pass up to six input meshes to either `render` or `view`; Hakowan arranges them
in a grid. With multiple inputs, each mesh is normalized to a comparable size.

```sh
hkw view front.obj side.obj back.obj -o comparison.html
```

## Inspect mesh attributes

`hkw inspect` lists a mesh's attributes, their domains, channel counts, and
minimum/maximum values. It does not render the mesh.

```sh
hkw inspect model.ply
```

Use this before selecting a field with `--material` or `--normal`.

## Common options

Most visualization options are shared by `render` and `view`. `--facet-id` is
available only with `render`. Run the action's `--help` for all options and
defaults.

| Option | Purpose |
|---|---|
| `-o`, `--output PATH` | Choose the output file. |
| `--backend {mitsuba,blender}` | Choose the native rendering backend for `hkw render`. |
| `--lighting {museum,studio}` | Choose the environment lighting preset for `hkw render` (default: museum). |
| `--resolution WIDTH HEIGHT` | Set output dimensions in pixels. |
| `--z-up` | Use Z as the vertical axis. |
| `--material NAME` | Choose a material, or use an attribute name to color by that field. |
| `--color COLOR` | Set the material color. |
| `-w`, `--wireframe` | Show mesh edges. |
| `--wire-thickness PIXELS` | Set wireframe, seam, or field-line thickness. |
| `--point-cloud` | Display the mesh as a point cloud. |
| `--clip AXIS[:VALUE]` | Slice the mesh with a plane, keeping the selected side of `x`, `y`, `z`, `-x`, `-y`, or `-z`. `VALUE` is a fraction of the bounding-box size (default `0.5`); the cross-section is left open, not capped. For a negative axis, use the equals form, such as `--clip=-y:0.3`. |
| `--albedo`, `--depth`, `--shading-normal` | Request diagnostic render passes. |
| `--seams`, `--uv` | Show UV seams or the UV layout. |
| `--vector-field ATTR`, `--cross-field ATTR` | Visualize a vector or cross field. |
| `--singularity` | Mark vertices whose valence differs from the regular triangle/quad valence. |

With Mitsuba or Blender, diagnostic passes are saved alongside the beauty
image. WebGL image capture uses the requested pass as its output and supports
one diagnostic pass at a time.
