"""Versioned, JSON-safe public specification models for Hakowan."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Annotated, Any, Literal, TypeAlias

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ..common.envmaps import validate_envmap_source


SCHEMA_VERSION = "1.1"
SCHEMA_URL = "https://hakowan.github.io/hakowan/schema/v1.json"
MAX_SPEC_NESTING = 64


def _ensure_spec_nesting(value: Any) -> None:
    """Reject recursive specification structures before conversion recurses."""
    stack: list[tuple[Any, int]] = [(value, 0)]
    while stack:
        current, depth = stack.pop()
        if depth > MAX_SPEC_NESTING:
            raise ValueError(
                f"Specification nesting exceeds {MAX_SPEC_NESTING} levels."
            )
        children: Iterable[Any]
        if isinstance(current, BaseModel):
            children = (getattr(current, name) for name in type(current).model_fields)
        elif isinstance(current, Mapping):
            children = current.values()
        elif isinstance(current, (list, tuple)):
            children = iter(current)
        else:
            continue
        stack.extend((child, depth + 1) for child in children)


class SpecModel(BaseModel):
    """Strict immutable base for every public specification node."""

    model_config = ConfigDict(
        extra="forbid", frozen=True, populate_by_name=True, allow_inf_nan=False
    )


Number: TypeAlias = int | float
NonNegativeNumber: TypeAlias = (
    Annotated[int, Field(ge=0)] | Annotated[float, Field(ge=0.0)]
)
Vector: TypeAlias = list[Number]
Vec3: TypeAlias = Annotated[list[Number], Field(min_length=3, max_length=3)]
Matrix: TypeAlias = list[list[Number]]
Matrix3: TypeAlias = Annotated[list[Vec3], Field(min_length=3, max_length=3)]
Matrix4: TypeAlias = Annotated[
    list[Annotated[list[Number], Field(min_length=4, max_length=4)]],
    Field(min_length=4, max_length=4),
]
RoiBox: TypeAlias = Annotated[list[Vec3], Field(min_length=2, max_length=2)]
ColorValue: TypeAlias = Number | str | list[Number]
DielectricColorValue: TypeAlias = (
    Number | str | Annotated[list[Number], Field(min_length=3, max_length=4)]
)


class ExpressionSpec(SpecModel):
    """Restricted expression used by serializable filters and custom scales."""

    kind: Literal["expression"] = "expression"
    source: str = Field(min_length=1, max_length=1024)

    @field_validator("source")
    @classmethod
    def validate_source(cls, value: str) -> str:
        """Validate expression syntax against the safe evaluator allowlist."""
        from .expression import compile_expression

        compile_expression(value)
        return value


class FunctionRefSpec(SpecModel):
    """Reference a trusted callable supplied through a function resolver."""

    kind: Literal["function"] = "function"
    id: str = Field(min_length=1)


CallableSpec = Annotated[ExpressionSpec | FunctionRefSpec, Field(discriminator="kind")]


class UniformScaleSpec(SpecModel):
    kind: Literal["uniform"] = "uniform"
    factor: float


class LogScaleSpec(SpecModel):
    kind: Literal["log"] = "log"
    base: float = Field(default=10.0, gt=1.0)


class ClipScaleSpec(SpecModel):
    kind: Literal["clip"] = "clip"
    domain: tuple[float, float]


class NormalizeScaleSpec(SpecModel):
    kind: Literal["normalize"] = "normalize"
    range_min: Number | Vector
    range_max: Number | Vector
    domain_min: Number | Vector | None = None
    domain_max: Number | Vector | None = None


class AffineScaleSpec(SpecModel):
    kind: Literal["affine"] = "affine"
    matrix: Matrix


class NormScaleSpec(SpecModel):
    kind: Literal["norm"] = "norm"
    order: float = 2.0


class CustomScaleSpec(SpecModel):
    kind: Literal["custom"] = "custom"
    function: CallableSpec


class AttributeSpec(SpecModel):
    """Reference an attribute with an ordered scale chain and optional unit."""

    name: str = Field(min_length=1)
    scales: tuple["ScaleSpec", ...] = ()
    unit: str | None = None


class OffsetScaleSpec(SpecModel):
    kind: Literal["offset"] = "offset"
    offset: AttributeSpec


ScaleSpec = Annotated[
    UniformScaleSpec
    | LogScaleSpec
    | ClipScaleSpec
    | NormalizeScaleSpec
    | AffineScaleSpec
    | NormScaleSpec
    | CustomScaleSpec
    | OffsetScaleSpec,
    Field(discriminator="kind"),
]


class UniformTextureSpec(SpecModel):
    kind: Literal["uniform"] = "uniform"
    color: ColorValue


class ImageTextureSpec(SpecModel):
    kind: Literal["image"] = "image"
    path: str = Field(min_length=1)
    uv: AttributeSpec | None = None
    raw: bool = False
    saturation: float = Field(default=1.0, ge=0.0)
    whiteness: float = Field(default=0.0, ge=0.0, le=1.0)


class CheckerboardTextureSpec(SpecModel):
    kind: Literal["checkerboard"] = "checkerboard"
    uv: AttributeSpec | None = None
    texture1: "TextureValue" = 0.8
    texture2: "TextureValue" = 0.2
    size: int = Field(default=8, ge=1)


class IsocontourTextureSpec(SpecModel):
    kind: Literal["isocontour"] = "isocontour"
    data: AttributeSpec
    ratio: float = Field(default=0.1, ge=0.0, le=1.0)
    texture1: "TextureValue" = 0.4
    texture2: "TextureValue" = 0.2
    num_contours: int = Field(default=8, ge=1)


class LegendSpec(SpecModel):
    title: str | None = None
    units: str | None = None
    ticks: int = Field(default=5, ge=2)
    format: str = ".3g"
    position: Literal["left", "right"] = "right"
    category_labels: dict[str, str] | None = None
    width: int = Field(default=180, ge=80)

    @field_validator("format")
    @classmethod
    def validate_format(cls, value: str) -> str:
        try:
            format(1.0, value)
        except ValueError as exc:
            raise ValueError(f"Invalid numeric format: {value!r}") from exc
        return value


class ScalarFieldTextureSpec(SpecModel):
    kind: Literal["scalar_field"] = "scalar_field"
    data: AttributeSpec
    colormap: str | list[ColorValue] = "viridis"
    domain: tuple[float, float] | None = None
    range: tuple[float, float] | None = None
    categories: bool = False
    reverse: bool = False
    legend: bool | LegendSpec = True

    @model_validator(mode="before")
    @classmethod
    def resolve_colormap_default(cls, value: Any) -> Any:
        """Use a qualitative default for categorical fields when omitted."""
        if isinstance(value, Mapping) and value.get("colormap") is None:
            result = dict(value)
            result["colormap"] = "set1" if result.get("categories") else "viridis"
            return result
        return value


TextureSpec = Annotated[
    UniformTextureSpec
    | ImageTextureSpec
    | CheckerboardTextureSpec
    | IsocontourTextureSpec
    | ScalarFieldTextureSpec,
    Field(discriminator="kind"),
]
TextureValue: TypeAlias = TextureSpec | ColorValue
ScalarTextureValue: TypeAlias = TextureSpec | Number


class MediumSpec(SpecModel):
    albedo: ColorValue = 0.75
    sigma_t: (
        NonNegativeNumber
        | Annotated[list[NonNegativeNumber], Field(min_length=3, max_length=3)]
        | None
    ) = None
    scale: float = 1.0


class MaterialBaseSpec(SpecModel):
    two_sided: bool = False
    back_side: "MaterialSpec | None" = None


class DiffuseMaterialSpec(MaterialBaseSpec):
    kind: Literal["diffuse"] = "diffuse"
    reflectance: TextureValue = 0.5


class ConductorMaterialSpec(MaterialBaseSpec):
    kind: Literal["conductor"] = "conductor"
    material: str


class RoughConductorMaterialSpec(MaterialBaseSpec):
    kind: Literal["rough_conductor"] = "rough_conductor"
    material: str
    distribution: Literal["beckmann", "ggx"] = "beckmann"
    alpha: ScalarTextureValue = 0.1


class PlasticMaterialSpec(MaterialBaseSpec):
    kind: Literal["plastic"] = "plastic"
    diffuse_reflectance: TextureValue = 0.5
    specular_reflectance: ScalarTextureValue = 1.0


class RoughPlasticMaterialSpec(MaterialBaseSpec):
    kind: Literal["rough_plastic"] = "rough_plastic"
    diffuse_reflectance: TextureValue = 0.5
    specular_reflectance: ScalarTextureValue = 1.0
    distribution: Literal["beckmann", "ggx"] = "beckmann"
    alpha: float = Field(default=0.1, ge=0.0, le=1.0)


class PrincipledMaterialBaseSpec(MaterialBaseSpec):
    color: TextureValue = 0.5
    roughness: ScalarTextureValue = 0.5
    metallic: ScalarTextureValue = 0.0
    anisotropic: float = Field(default=0.0, ge=0.0, le=1.0)
    spec_trans: float = Field(default=0.0, ge=0.0, le=1.0)
    eta: float = Field(default=1.5, gt=0.0)
    spec_tint: float = Field(default=0.0, ge=0.0, le=1.0)
    sheen: float = Field(default=0.0, ge=0.0, le=1.0)
    sheen_tint: float = Field(default=0.0, ge=0.0, le=1.0)
    flatness: float = Field(default=0.0, ge=0.0, le=1.0)


class PrincipledMaterialSpec(PrincipledMaterialBaseSpec):
    kind: Literal["principled"] = "principled"


class ThinPrincipledMaterialSpec(PrincipledMaterialBaseSpec):
    kind: Literal["thin_principled"] = "thin_principled"
    diff_trans: float = Field(default=0.0, ge=0.0, le=1.0)


class DielectricMaterialBaseSpec(MaterialBaseSpec):
    int_ior: str | float = "bk7"
    ext_ior: str | float = "air"
    medium: MediumSpec | None = None
    specular_reflectance: float = 1.0
    specular_transmittance: float = 1.0


class DielectricMaterialSpec(DielectricMaterialBaseSpec):
    kind: Literal["dielectric"] = "dielectric"
    color: DielectricColorValue = "white"


class ThinDielectricMaterialSpec(DielectricMaterialBaseSpec):
    kind: Literal["thin_dielectric"] = "thin_dielectric"
    color: DielectricColorValue = "white"


class RoughDielectricMaterialSpec(DielectricMaterialBaseSpec):
    kind: Literal["rough_dielectric"] = "rough_dielectric"
    distribution: Literal["beckmann", "ggx"] = "beckmann"
    color: DielectricColorValue = "white"
    alpha: ScalarTextureValue = 0.1


class HairMaterialSpec(MaterialBaseSpec):
    kind: Literal["hair"] = "hair"
    eumelanin: float = Field(default=1.3, ge=0.0)
    pheomelanin: float = Field(default=0.2, ge=0.0)
    color: TextureValue | None = None
    root_color: ColorValue | None = None
    tip_color: ColorValue | None = None
    color_variation: float = Field(default=0.0, ge=0.0, le=1.0)


MaterialSpec = Annotated[
    DiffuseMaterialSpec
    | ConductorMaterialSpec
    | RoughConductorMaterialSpec
    | PlasticMaterialSpec
    | RoughPlasticMaterialSpec
    | PrincipledMaterialSpec
    | ThinPrincipledMaterialSpec
    | DielectricMaterialSpec
    | ThinDielectricMaterialSpec
    | RoughDielectricMaterialSpec
    | HairMaterialSpec,
    Field(discriminator="kind"),
]


class BendStyleSpec(SpecModel):
    kind: Literal["bend"] = "bend"
    direction: AttributeSpec
    bend_type: Literal["n", "r", "s"] = "n"


class PositionChannelSpec(SpecModel):
    kind: Literal["position"] = "position"
    data: AttributeSpec


class NormalChannelSpec(SpecModel):
    kind: Literal["normal"] = "normal"
    data: AttributeSpec


class SizeChannelSpec(SpecModel):
    kind: Literal["size"] = "size"
    data: float | AttributeSpec
    space: Literal["world", "scene", "screen"] = "world"


class ShapeChannelSpec(SpecModel):
    kind: Literal["shape"] = "shape"
    base_shape: Literal["sphere", "disk", "cube"] = "sphere"
    orientation: AttributeSpec | None = None


class VectorFieldChannelSpec(SpecModel):
    kind: Literal["vector_field"] = "vector_field"
    data: AttributeSpec
    refinement_level: int = Field(default=0, ge=0)
    style: BendStyleSpec | None = None
    end_type: Literal["point", "arrow", "flat"] = "point"
    normalize: bool = False


class CovarianceChannelSpec(SpecModel):
    kind: Literal["covariance"] = "covariance"
    data: AttributeSpec
    full: bool = False


class BumpMapChannelSpec(SpecModel):
    kind: Literal["bump_map"] = "bump_map"
    texture: TextureValue
    scale: float = 1.0


class NormalMapChannelSpec(SpecModel):
    kind: Literal["normal_map"] = "normal_map"
    texture: TextureValue


class ChannelsSpec(SpecModel):
    position: PositionChannelSpec | None = None
    normal: NormalChannelSpec | None = None
    size: SizeChannelSpec | None = None
    shape: ShapeChannelSpec | None = None
    vector_field: VectorFieldChannelSpec | None = None
    covariance: CovarianceChannelSpec | None = None
    material: MaterialSpec | None = None
    bump_map: BumpMapChannelSpec | None = None
    normal_map: NormalMapChannelSpec | None = None


class FilterTransformSpec(SpecModel):
    kind: Literal["filter"] = "filter"
    data: AttributeSpec | None = None
    condition: CallableSpec | None = None


class ClipTransformSpec(SpecModel):
    kind: Literal["clip"] = "clip"
    point: Vec3 = Field(default_factory=lambda: [0.0, 0.0, 0.0])
    normal: Vec3 = Field(default_factory=lambda: [1.0, 0.0, 0.0])


class UVMeshTransformSpec(SpecModel):
    kind: Literal["uv_mesh"] = "uv_mesh"
    uv: AttributeSpec | None = None


class AffineTransformSpec(SpecModel):
    kind: Literal["affine"] = "affine"
    matrix: Matrix3 | Matrix4


class PrincipalAxesTransformSpec(SpecModel):
    kind: Literal["principal_axes"] = "principal_axes"
    frame: Matrix3 = Field(
        default_factory=lambda: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    )
    orthonormalize_frame: bool = True


class NormalizeTransformSpec(SpecModel):
    kind: Literal["normalize"] = "normalize"
    normalize_normals: bool = True
    normalize_tangents_bitangents: bool = True


class ComputeTransformSpec(SpecModel):
    kind: Literal["compute"] = "compute"
    x: str | None = None
    y: str | None = None
    z: str | None = None
    normal: str | None = None
    vertex_normal: str | None = None
    facet_normal: str | None = None
    component: str | None = None


class ExplodeTransformSpec(SpecModel):
    kind: Literal["explode"] = "explode"
    pieces: AttributeSpec
    magnitude: float = 1.0


class NormTransformSpec(SpecModel):
    kind: Literal["norm"] = "norm"
    data: AttributeSpec
    norm_attr_name: str
    order: int = 2


class BoundaryTransformSpec(SpecModel):
    kind: Literal["boundary"] = "boundary"
    attributes: tuple[str, ...] = ()


class StreamlineTransformSpec(SpecModel):
    kind: Literal["streamline"] = "streamline"
    vec_field: AttributeSpec
    n: int = Field(default=50, ge=1)
    cross_field: bool = True
    length: float | None = Field(default=None, gt=0.0)
    seed: int = 0
    min_length: int = Field(default=3, ge=1)
    max_steps: int | None = Field(default=None, ge=1)
    id_attr_name: str = Field(default="_hakowan_streamline_id", min_length=1)


class FurTransformSpec(SpecModel):
    kind: Literal["fur"] = "fur"
    vec_field: AttributeSpec
    n: int = Field(default=2000, ge=1)
    length: float | None = Field(default=None, gt=0.0)
    lift: float = Field(default=30.0, ge=0.0, le=90.0)
    curl: float = Field(default=0.35, ge=0.0)
    segments: int = Field(default=6, ge=1)
    root_radius: float | None = Field(default=None, ge=0.0)
    tip_radius: float = Field(default=0.0, ge=0.0)
    randomness: float = Field(default=0.3, ge=0.0, le=1.0)
    follow_surface: bool = False
    children: int = Field(default=0, ge=0)
    clump: float = Field(default=0.6, ge=0.0, le=1.0)
    spread: float | None = Field(default=None, ge=0.0)
    seed: int = 0


TransformSpec = Annotated[
    FilterTransformSpec
    | ClipTransformSpec
    | UVMeshTransformSpec
    | AffineTransformSpec
    | PrincipalAxesTransformSpec
    | NormalizeTransformSpec
    | ComputeTransformSpec
    | ExplodeTransformSpec
    | NormTransformSpec
    | BoundaryTransformSpec
    | StreamlineTransformSpec
    | FurTransformSpec,
    Field(discriminator="kind"),
]


class MeshFileDataSpec(SpecModel):
    kind: Literal["mesh_file"] = "mesh_file"
    path: str = Field(min_length=1)
    roi_box: RoiBox | None = None


class ExternalDataSpec(SpecModel):
    kind: Literal["external"] = "external"
    id: str = Field(min_length=1)
    roi_box: RoiBox | None = None


DataSpec = Annotated[MeshFileDataSpec | ExternalDataSpec, Field(discriminator="kind")]


class AnnotationSpec(SpecModel):
    text: str = Field(min_length=1)
    position: tuple[float, float] = (0.02, 0.02)
    color: ColorValue = "white"
    font_size: int = Field(default=16, gt=0)
    anchor: Literal["left", "center", "right"] = "left"
    background: ColorValue | None = None
    padding: int = Field(default=4, ge=0)

    @field_validator("position")
    @classmethod
    def validate_position(cls, value: tuple[float, float]) -> tuple[float, float]:
        if not all(0.0 <= component <= 1.0 for component in value):
            raise ValueError("Annotation position values must be in [0, 1].")
        return value


class WorldAnnotationSpec(SpecModel):
    """Readable text for a local 3D geometry point, with an optional leader."""

    kind: Literal["world"]
    text: str = Field(min_length=1)
    position: tuple[float, float, float]
    color: ColorValue = "white"
    font_size: int = Field(default=16, gt=0)
    background: ColorValue | None = "black"
    padding: int = Field(default=4, ge=0)
    offset: tuple[float, float] | None = None
    arrow: bool = True


class LayerPropertiesSpec(SpecModel):
    """Properties contributed by one node in a composed layer tree."""

    data: DataSpec | None = None
    mark: Literal["point", "curve", "surface"] | None = None
    channels: ChannelsSpec = Field(default_factory=ChannelsSpec)
    transforms: tuple[TransformSpec, ...] = ()
    name: str | None = None
    annotations: tuple[AnnotationSpec | WorldAnnotationSpec, ...] = ()


class LayerNodeSpec(SpecModel):
    kind: Literal["layer"] = "layer"
    spec: LayerPropertiesSpec = Field(default_factory=LayerPropertiesSpec)


class InheritNodeSpec(SpecModel):
    kind: Literal["inherit"] = "inherit"
    spec: LayerPropertiesSpec = Field(default_factory=LayerPropertiesSpec)
    child: "NodeSpec"


class OverlayNodeSpec(SpecModel):
    kind: Literal["overlay"] = "overlay"
    spec: LayerPropertiesSpec = Field(default_factory=LayerPropertiesSpec)
    children: tuple["NodeSpec", ...] = Field(min_length=2)


class LayoutNodeSpec(SpecModel):
    kind: Literal["layout"] = "layout"
    spec: LayerPropertiesSpec = Field(default_factory=LayerPropertiesSpec)
    axis: Literal["x", "y", "z"] = "x"
    gap: float = 0.05
    normalize: bool = False
    reverse: bool = False
    children: tuple["NodeSpec", ...] = Field(min_length=2)


NodeSpec = Annotated[
    LayerNodeSpec | InheritNodeSpec | OverlayNodeSpec | LayoutNodeSpec,
    Field(discriminator="kind"),
]


def _contains_v1_1_feature(value: Any) -> bool:
    if isinstance(value, WorldAnnotationSpec):
        return True
    if isinstance(value, MediumSpec) and value.sigma_t is not None:
        return True
    if (
        isinstance(
            value,
            (
                DielectricMaterialSpec,
                ThinDielectricMaterialSpec,
                RoughDielectricMaterialSpec,
            ),
        )
        and value.color != "white"
    ):
        return True
    if isinstance(value, SpecModel):
        return any(
            _contains_v1_1_feature(getattr(value, name))
            for name in type(value).model_fields
        )
    if isinstance(value, (tuple, list)):
        return any(_contains_v1_1_feature(item) for item in value)
    return False


class PerspectiveCameraBaseSpec(SpecModel):
    eye: Vec3 = Field(default_factory=lambda: [0.0, 0.0, 5.0])
    target: Vec3 = Field(default_factory=lambda: [0.0, 0.0, 0.0])
    up: Vec3 = Field(default_factory=lambda: [0.0, 1.0, 0.0])
    fov: float = Field(default=28.8415, gt=0.0, lt=180.0)
    fov_axis: Literal["x", "y", "diagonal", "smaller", "larger"] = "smaller"
    near: float = Field(default=0.01, gt=0.0)
    far: float = Field(default=10000.0, gt=0.0)

    @model_validator(mode="after")
    def validate_camera(self):
        if self.eye == self.target:
            raise ValueError("Camera eye and target must differ.")
        if self.far <= self.near:
            raise ValueError("Camera far must be greater than near.")
        return self


class PerspectiveCameraSpec(PerspectiveCameraBaseSpec):
    kind: Literal["perspective"] = "perspective"


class OrthographicCameraSpec(SpecModel):
    kind: Literal["orthographic"] = "orthographic"
    eye: Vec3 = Field(default_factory=lambda: [0.0, 0.0, 5.0])
    target: Vec3 = Field(default_factory=lambda: [0.0, 0.0, 0.0])
    up: Vec3 = Field(default_factory=lambda: [0.0, 1.0, 0.0])
    near: float = Field(default=0.01, gt=0.0)
    far: float = Field(default=10000.0, gt=0.0)
    scale: float = Field(default=2.0, gt=0.0)

    @model_validator(mode="after")
    def validate_camera(self):
        if self.eye == self.target:
            raise ValueError("Camera eye and target must differ.")
        if self.far <= self.near:
            raise ValueError("Camera far must be greater than near.")
        return self


class ThinLensCameraSpec(PerspectiveCameraBaseSpec):
    kind: Literal["thin_lens"] = "thin_lens"
    aperture_radius: float = Field(default=0.1, ge=0.0)
    focus_distance: float = Field(default=0.0, ge=0.0)


CameraSpec = Annotated[
    PerspectiveCameraSpec | OrthographicCameraSpec | ThinLensCameraSpec,
    Field(discriminator="kind"),
]


class PointLightSpec(SpecModel):
    kind: Literal["point"] = "point"
    position: Vec3 = Field(default_factory=lambda: [0.0, 0.0, 5.0])
    color: ColorValue = "white"
    intensity: float = Field(default=1.0, ge=0.0)


class DirectionalLightSpec(SpecModel):
    kind: Literal["directional"] = "directional"
    direction: Vec3 = Field(default_factory=lambda: [0.0, 0.0, -1.0])
    color: ColorValue = "white"
    intensity: float = Field(default=1.0, ge=0.0)

    @model_validator(mode="after")
    def validate_direction(self):
        if sum(value * value for value in self.direction) <= 1e-20:
            raise ValueError("Directional light direction must be non-zero.")
        return self


LightSpec = Annotated[
    PointLightSpec | DirectionalLightSpec, Field(discriminator="kind")
]


_UnitColorChannel: TypeAlias = Annotated[float, Field(ge=0.0, le=1.0)]
_EnvironmentColorValue: TypeAlias = (
    str
    | _UnitColorChannel
    | Annotated[list[_UnitColorChannel], Field(min_length=3, max_length=4)]
)


class EnvironmentSpec(SpecModel):
    model_config = ConfigDict(
        json_schema_extra={
            "not": {
                "required": ["path", "preset"],
                "properties": {
                    "path": {"type": "string"},
                    "preset": {"not": {"type": "null"}},
                },
            }
        }
    )

    enabled: bool = True
    path: str | None = None
    preset: _EnvironmentColorValue | None = None
    scale: float = Field(default=1.0, ge=0.0)
    up: Vec3 = Field(default_factory=lambda: [0.0, 1.0, 0.0])
    rotation: float = 180.0
    visible: bool = False

    @model_validator(mode="after")
    def validate_source(self) -> "EnvironmentSpec":
        validate_envmap_source(self.path, self.preset)
        return self


class OutputSettingsSpec(SpecModel):
    width: int = Field(default=1024, gt=0)
    height: int = Field(default=800, gt=0)
    background: (
        Literal["auto", "light", "dark", "black", "white", "transparent"] | None
    ) = None
    passes: tuple[Literal["beauty", "albedo", "depth", "normal", "facet_id"], ...] = (
        "beauty",
    )
    sampler_seed: int = 0

    @field_validator("passes")
    @classmethod
    def validate_passes(cls, value):
        if len(set(value)) != len(value):
            raise ValueError("Output passes must not contain duplicates.")
        return value


class SceneSettingsSpec(SpecModel):
    camera: CameraSpec | None = None

    lights: tuple[LightSpec, ...] | None = None
    environment: EnvironmentSpec | None = None
    output: OutputSettingsSpec | None = None


def _strip_v1_1_defaults(node: NodeSpec, payload: dict[str, Any]) -> None:
    """Follow typed material paths so user dictionaries remain untouched."""
    material = node.spec.channels.material
    material_payload = payload["spec"]["channels"]["material"]
    while material is not None:
        if isinstance(
            material,
            (
                DielectricMaterialSpec,
                ThinDielectricMaterialSpec,
                RoughDielectricMaterialSpec,
            ),
        ):
            if material.color == "white":
                material_payload.pop("color", None)
            if material.medium is not None and material.medium.sigma_t is None:
                material_payload["medium"].pop("sigma_t", None)
        material = material.back_side
        material_payload = material_payload["back_side"]

    if isinstance(node, InheritNodeSpec):
        _strip_v1_1_defaults(node.child, payload["child"])
    elif isinstance(node, (OverlayNodeSpec, LayoutNodeSpec)):
        for child, child_payload in zip(
            node.children, payload["children"], strict=True
        ):
            _strip_v1_1_defaults(child, child_payload)


class FigureSpec(SpecModel):
    """Canonical versioned Hakowan visualization specification."""

    @model_validator(mode="before")
    @classmethod
    def validate_nesting(cls, value: Any) -> Any:
        _ensure_spec_nesting(value)
        return value

    schema_url: Literal["https://hakowan.github.io/hakowan/schema/v1.json"] = Field(
        default="https://hakowan.github.io/hakowan/schema/v1.json", alias="$schema"
    )
    version: Literal["1.0", "1.1"] = "1.1"
    root: NodeSpec
    scene: SceneSettingsSpec | None = None

    @model_validator(mode="after")
    def validate_version_features(self) -> "FigureSpec":
        """Reject fields introduced after the declared schema version."""
        if self.version == "1.0":
            if self.scene is not None:
                raise ValueError(
                    "FigureSpec version 1.0 does not support scene settings."
                )
            if _contains_v1_1_feature(self.root):
                raise ValueError(
                    "FigureSpec version 1.0 does not support world annotations, "
                    "dielectric transmission tints, or medium extinction coefficients."
                )
        return self

    def to_dict(self) -> dict[str, Any]:
        """Return the JSON-safe document, omitting new defaults for older readers."""
        payload = self.model_dump(mode="json", by_alias=True, exclude_none=False)
        _strip_v1_1_defaults(self.root, payload["root"])
        if (
            self.scene is not None
            and self.scene.environment is not None
            and self.scene.environment.preset is None
        ):
            payload["scene"]["environment"].pop("preset")
        return payload

    def to_json(self, *, indent: int | None = 2, canonical: bool = False) -> str:
        """Serialize with sorted keys and optional canonical compact formatting."""
        payload = self.to_dict()
        return json.dumps(
            payload,
            indent=None if canonical else indent,
            sort_keys=True,
            separators=(",", ":") if canonical else None,
            allow_nan=False,
        )

    def save(self, path: str | Path, *, indent: int | None = 2) -> None:
        """Write the specification as UTF-8 JSON followed by a newline."""
        Path(path).write_text(self.to_json(indent=indent) + "\n", encoding="utf-8")

    @classmethod
    def from_json(cls, text: str | bytes) -> "FigureSpec":
        """Parse and validate a FigureSpec from JSON text or bytes."""
        return cls.model_validate_json(text)

    @classmethod
    def load(cls, path: str | Path) -> "FigureSpec":
        """Read and validate a FigureSpec from a UTF-8 JSON file."""
        return cls.from_json(Path(path).read_text(encoding="utf-8"))


def json_schema() -> dict[str, Any]:
    """Return the documented canonical Hakowan JSON Schema."""
    from .schema_docs import enrich_schema

    result = FigureSpec.model_json_schema(by_alias=True)
    result["$id"] = SCHEMA_URL
    return enrich_schema(result)


FigureSpec.model_rebuild()


__all__ = [
    "SCHEMA_URL",
    "SCHEMA_VERSION",
    "AnnotationSpec",
    "WorldAnnotationSpec",
    "AttributeSpec",
    "FigureSpec",
    "FunctionRefSpec",
    "ExpressionSpec",
    "LayerPropertiesSpec",
    "NodeSpec",
    "json_schema",
]
