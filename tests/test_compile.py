import pytest
import hakowan as hkw
import hakowan.compiler
import lagrange
import numpy as np
import numpy.typing as npt
import pathlib


class TestCompile:
    def test_compile(self):
        data = lagrange.SurfaceMesh()
        l1 = hkw.layer().data(data)
        root = l1.mark(hkw.mark.Surface)
        scene = hkw.compiler.compile(root)
        assert len(scene.views) == 1

    def test_apply_transform(self, two_triangles):
        mesh = two_triangles

        base = hkw.layer().data(mesh).mark(hkw.mark.Surface)
        l1 = base.transform(
            hkw.transform.Filter(
                data=hkw.attribute(name="facet_index"),
                condition=lambda v: v % 2 == 0,
            )
        )
        scene = hkw.compiler.compile(l1)
        assert len(scene) == 1
        assert scene[0].data_frame.mesh.num_facets == 1

    def test_in_place_transform_matches_non_in_place(self, triangle):
        # Chained translate-then-scale must produce the same composition whether
        # the calls are in-place or not. Both read "translate first, then scale":
        # x -> 2 * (x + [10, 0, 0]).
        from hakowan.compiler.compile import condense_layer_tree_to_scene
        from hakowan.compiler.transform import apply_transform

        def global_after_transforms(layer):
            scene, _ = condense_layer_tree_to_scene(layer)
            for v in scene:
                apply_transform(v)
            return scene[0].global_transform

        non_ip = (
            hkw.layer(data=triangle, mark=hkw.mark.Surface)
            .translate([10.0, 0.0, 0.0])
            .scale(2.0)
        )
        in_ip = (
            hkw.layer(data=triangle, mark=hkw.mark.Surface)
            .translate([10.0, 0.0, 0.0], in_place=True)
            .scale(2.0, in_place=True)
        )

        g_non = global_after_transforms(non_ip)
        g_in = global_after_transforms(in_ip)
        assert np.allclose(g_non, g_in)

        expected = np.diag([2.0, 2.0, 2.0, 1.0])
        expected[:3, 3] = [20.0, 0.0, 0.0]
        assert np.allclose(g_in, expected)

    def test_position_with_scale(self, triangle):
        mesh = triangle
        bbox_min = np.amin(mesh.vertices, axis=0)
        bbox_max = np.amax(mesh.vertices, axis=0)

        base = hkw.layer(data=mesh, mark=hkw.mark.Surface)
        l1 = base.channel(
            position=hkw.channel.Position(
                data=hkw.attribute(
                    name=mesh.attr_name_vertex_to_position,
                    scale=hkw.scale.Uniform(factor=2.0),
                )
            )
        )

        scene = hkw.compiler.compile(l1)
        assert len(scene) == 1
        out_mesh = scene[0].data_frame.mesh

        out_bbox_min = np.amin(out_mesh.vertices, axis=0)
        out_bbox_max = np.amax(out_mesh.vertices, axis=0)

        assert bbox_min * 2 == pytest.approx(out_bbox_min)
        assert bbox_max * 2 == pytest.approx(out_bbox_max)
        original_vertices = mesh.vertices.copy()
        np.testing.assert_allclose(out_mesh.vertices, original_vertices * 2)
        out_mesh.vertices[0] += 1
        np.testing.assert_array_equal(mesh.vertices, original_vertices)

    def test_uv_with_scale(self, triangle):
        mesh = triangle
        attr_ids = mesh.get_matching_attribute_ids(usage=lagrange.AttributeUsage.UV)
        assert len(attr_ids) > 0

        uv_attr_id = attr_ids[0]
        uv_attr_name = mesh.get_attribute_name(uv_attr_id)
        uv_attr = mesh.indexed_attribute(uv_attr_id)
        uv_values = uv_attr.values.data
        bbox_min = np.amin(uv_values, axis=0)
        bbox_max = np.amax(uv_values, axis=0)

        base = hkw.layer(data=mesh, mark=hkw.mark.Surface)
        light_material = hkw.texture.Uniform(color=0.2)
        dark_material = hkw.texture.Uniform(color=0.8)
        checkerboard = hkw.texture.Checkerboard(
            uv=hkw.attribute(name=uv_attr_name, scale=hkw.scale.Uniform(factor=2.0)),
            texture1=light_material,
            texture2=dark_material,
        )
        l1 = base.channel(material=hkw.material.Diffuse(reflectance=checkerboard))

        scene = hkw.compiler.compile(l1)
        assert len(scene) == 1
        out_mesh = scene[0].data_frame.mesh

        for attr_id in out_mesh.get_matching_attribute_ids(
            usage=lagrange.AttributeUsage.UV
        ):
            attr_name = out_mesh.get_attribute_name(attr_id)
            if attr_name.startswith("_hakowan"):
                assert out_mesh.has_attribute(attr_name)
                assert not out_mesh.is_attribute_indexed(attr_name)
                out_uv_values = out_mesh.attribute(attr_name).data
                out_bbox_min = np.amin(out_uv_values, axis=0)
                out_bbox_max = np.amax(out_uv_values, axis=0)

                assert bbox_min * 2 == pytest.approx(out_bbox_min)
                assert bbox_max * 2 == pytest.approx(out_bbox_max)

    def test_scalar_field(self, triangle):
        mesh = triangle

        base = hkw.layer(data=mesh, mark=hkw.mark.Surface)
        mat = hkw.material.Diffuse(
            reflectance=hkw.texture.ScalarField(
                data=hkw.attribute(name="vertex_data"), colormap="viridis"
            )
        )
        l1 = base.channel(material=mat)

        scene = hkw.compiler.compile(l1)
        assert len(scene) == 1
        out_mesh = scene[0].data_frame.mesh

        color_attr_ids = out_mesh.get_matching_attribute_ids(
            usage=lagrange.AttributeUsage.Color
        )
        assert len(color_attr_ids) == 1
        color_attr_id = color_attr_ids[0]
        color_attr_name = out_mesh.get_attribute_name(color_attr_id)
        assert color_attr_name.startswith("vertex_")
        color_attr = out_mesh.attribute(color_attr_id)
        assert color_attr.usage == lagrange.AttributeUsage.Color
        assert color_attr.element_type == lagrange.AttributeElement.Vertex
        assert color_attr.num_channels == 3

        colors = color_attr.data
        assert colors[0] == pytest.approx([0.267004, 0.004874, 0.329415])
        assert colors[2] == pytest.approx([0.993248, 0.906157, 0.143936])
        assert np.amax(np.absolute(colors[1] - colors[0])) > 0.1
        assert np.amax(np.absolute(colors[1] - colors[2])) > 0.1

    def test_size_field(self, triangle):
        mesh = triangle

        base = hkw.layer(data=mesh, mark=hkw.mark.Point)
        l1 = base.channel(size=0.1)

        scene = hkw.compiler.compile(l1)
        assert len(scene) == 1
        view = scene[0]
        assert view.size_channel is not None
        assert view.size_channel.data == 0.1

    def test_multiple_views(self, triangle, two_triangles):
        mesh1 = triangle
        mesh2 = two_triangles

        l1 = hkw.layer(data=mesh1)
        l2 = hkw.layer(data=mesh2)
        combined = (l1 + l2).mark(hkw.mark.Surface)

        scene = hkw.compiler.compile(combined)
        assert len(scene) == 2

        assert scene[0].data_frame.mesh.num_facets == 1
        assert scene[1].data_frame.mesh.num_facets == 2

    def test_vector_field(self, triangle):
        mesh = triangle
        attr_id = lagrange.compute_vertex_normal(mesh)
        attr_name = mesh.get_attribute_name(attr_id)

        base = hkw.layer(data=mesh, mark=hkw.mark.Curve)
        base = base.channel(vector_field=attr_name)

        scene = hkw.compiler.compile(base)
        assert len(scene) == 1

        assert scene[0].vector_field_channel is not None

    def test_vector_field_normalize(self, triangle):
        mesh = triangle
        vecs = np.array([[3.0, 0, 0], [0, 4, 0], [0, 0, 0.5]], dtype=np.float64)
        mesh.create_attribute(
            "vec",
            element=lagrange.AttributeElement.Vertex,
            usage=lagrange.AttributeUsage.Vector,
            initial_values=vecs,
        )

        base = hkw.layer(data=mesh, mark=hkw.mark.Curve)
        base = base.channel(
            vector_field=hkw.channel.VectorField(data="vec", normalize=True)
        )
        view = hkw.compiler.compile(base)[0]
        name = view.vector_field_channel.data._internal_name
        unit = np.asarray(view.data_frame.mesh.attribute(name).data)
        assert np.allclose(np.linalg.norm(unit, axis=1), 1.0)

    def test_vector_field_normalize_with_scale(self, triangle):
        mesh = triangle
        vecs = np.array([[3.0, 0, 0], [0, 4, 0], [0, 0, 0.5]], dtype=np.float64)
        mesh.create_attribute(
            "vec",
            element=lagrange.AttributeElement.Vertex,
            usage=lagrange.AttributeUsage.Vector,
            initial_values=vecs,
        )

        # Normalization happens before the uniform scale, so all arrows end up
        # with the common length 0.1.
        base = hkw.layer(data=mesh, mark=hkw.mark.Curve)
        base = base.channel(
            vector_field=hkw.channel.VectorField(
                data=hkw.attribute("vec", scale=hkw.scale.Uniform(factor=0.1)),
                normalize=True,
            )
        )
        view = hkw.compiler.compile(base)[0]
        name = view.vector_field_channel.data._internal_name
        vec = np.asarray(view.data_frame.mesh.attribute(name).data)
        assert np.allclose(np.linalg.norm(vec, axis=1), 0.1)

    def test_norm_size(self, triangle):
        mesh = triangle
        vecs = np.array([[3.0, 0, 0], [0, 4, 0], [0, 0, 0.5]], dtype=np.float64)
        mesh.create_attribute(
            "vec",
            element=lagrange.AttributeElement.Vertex,
            usage=lagrange.AttributeUsage.Vector,
            initial_values=vecs,
        )

        base = hkw.layer(data=mesh, mark=hkw.mark.Point)
        base = base.channel(size=hkw.norm("vec"))
        view = hkw.compiler.compile(base)[0]
        assert view.size_channel is not None
        name = view.size_channel.data._internal_name
        mags = np.asarray(view.data_frame.mesh.attribute(name).data).reshape(-1)
        assert np.allclose(sorted(mags), [0.5, 3.0, 4.0])

    def test_norm_with_scale(self, triangle):
        mesh = triangle
        vecs = np.array([[3.0, 0, 0], [0, 4, 0], [0, 0, 0.5]], dtype=np.float64)
        mesh.create_attribute(
            "vec",
            element=lagrange.AttributeElement.Vertex,
            usage=lagrange.AttributeUsage.Vector,
            initial_values=vecs,
        )

        base = hkw.layer(data=mesh, mark=hkw.mark.Point)
        base = base.channel(size=hkw.norm("vec", scale=2.0))
        view = hkw.compiler.compile(base)[0]
        name = view.size_channel.data._internal_name
        mags = np.asarray(view.data_frame.mesh.attribute(name).data).reshape(-1)
        assert np.allclose(sorted(mags), [1.0, 6.0, 8.0])

    def test_norm_facet(self, two_triangles):
        mesh = two_triangles
        vecs = np.array([[3.0, 4.0, 0.0], [0.0, 0.0, 5.0]], dtype=np.float64)
        mesh.create_attribute(
            "vec",
            element=lagrange.AttributeElement.Facet,
            usage=lagrange.AttributeUsage.Vector,
            initial_values=vecs,
        )

        base = hkw.layer(data=mesh, mark=hkw.mark.Point)
        base = base.channel(size=hkw.norm("vec"))
        view = hkw.compiler.compile(base)[0]
        name = view.size_channel.data._internal_name
        mags = np.asarray(view.data_frame.mesh.attribute(name).data).reshape(-1)
        assert np.allclose(sorted(mags), [5.0, 5.0])

    def test_filter_transform(self, two_triangles):
        mesh = two_triangles
        bbox_min = np.amin(mesh.vertices, axis=0)
        bbox_max = np.amax(mesh.vertices, axis=0)
        base = (
            hkw.layer()
            .data(mesh)
            .mark(hkw.mark.Surface)
            .transform(
                hkw.transform.Filter(
                    data=hkw.attribute(name="facet_index"),
                    condition=lambda x: x % 2 == 0,
                )
            )
        )
        scene = hkw.compiler.compile(base)

        assert len(scene) == 1
        assert scene[0].data_frame.mesh.num_facets == 1
        bbox = scene[0].bbox
        assert np.all(bbox[0] == pytest.approx(bbox_min))
        assert np.all(bbox[1] == pytest.approx(bbox_max))

    def test_filter_default_condition_keeps_all(self, two_triangles):
        """Filter with default condition (no lambda) must keep every facet."""
        mesh = two_triangles
        base = (
            hkw.layer()
            .data(mesh)
            .mark(hkw.mark.Surface)
            .transform(hkw.transform.Filter())
        )
        scene = hkw.compiler.compile(base)
        assert len(scene) == 1
        assert scene[0].data_frame.mesh.num_facets == mesh.num_facets

    def test_uv_mesh_transform(self, triangle):
        mesh = triangle
        mesh.vertices[:, 2] = 1
        assert mesh.has_attribute("uv")
        assert mesh.has_attribute("vertex_index")
        assert mesh.has_attribute("facet_index")
        assert mesh.has_attribute("corner_index")

        base = hkw.layer(mesh).transform(hkw.transform.UVMesh(uv="uv"))
        base = base.channel(
            material=hkw.material.Principled(
                color=hkw.texture.ScalarField(data="vertex_index"),
                roughness=hkw.texture.ScalarField(data="facet_index"),
                metallic=hkw.texture.ScalarField(data="corner_index"),
            )
        )
        scene = hkw.compiler.compile(base)
        out_mesh = scene[0].data_frame.mesh

        assert len(scene) == 1
        assert out_mesh.num_facets == 1
        assert np.allclose(out_mesh.vertices[:, 2], 0)
        assert np.allclose(out_mesh.vertices[:, :2], mesh.vertices[:, :2])

    def test_affine_transform(self, triangle):
        mesh = triangle
        normal_attr_id = lagrange.compute_facet_normal(mesh)
        normal_attr_name = mesh.get_attribute_name(normal_attr_id)
        matrix = np.eye(4)
        matrix[0, 0] = 2.0  # Stretch in X direction
        l0 = hkw.layer(mesh).channel(normal=normal_attr_name)

        l1 = l0.transform(hkw.transform.Affine(matrix))
        scene0 = hkw.compiler.compile(l0)
        scene1 = hkw.compiler.compile(l1)

        assert len(scene0) == 1
        assert len(scene1) == 1

        view0 = scene0[0]
        view1 = scene1[0]

        vertices0 = view0.global_transform[:3, :3] @ view0.data_frame.mesh.vertices
        vertices1 = view1.global_transform[:3, :3] @ view1.data_frame.mesh.vertices

        bbox_min0 = np.amin(vertices0, axis=0)
        bbox_max0 = np.amax(vertices0, axis=0)
        bbox_size0 = bbox_max0 - bbox_min0
        bbox_min1 = np.amin(vertices1, axis=0)
        bbox_max1 = np.amax(vertices1, axis=0)
        bbox_size1 = bbox_max1 - bbox_min1

        # Bounding box size should be the same for X and Y direction.
        assert bbox_size0[0] == pytest.approx(bbox_size0[1])
        # Bounding box size in X should be twice as large as in Y direction.
        assert bbox_size1[0] == pytest.approx(bbox_size1[1] * 2)

    def test_compute_transform_component(self, triangle):
        mesh = lagrange.combine_meshes([triangle, triangle])
        base = (
            hkw.layer(mesh)
            .transform(hkw.transform.Compute(component="component"))
            .channel(
                material=hkw.material.Diffuse(
                    hkw.texture.ScalarField("component", colormap=[0.0, 1.0])
                )
            )
        )
        scene = hkw.compiler.compile(base)

        assert len(scene) == 1
        view = scene[0]
        out_mesh = view.data_frame.mesh
        color_attr_ids = out_mesh.get_matching_attribute_ids(
            usage=lagrange.AttributeUsage.Color
        )
        assert len(color_attr_ids) == 1

    def test_compute_transform_groups_edges_by_shared_vertex(self):
        mesh = lagrange.SurfaceMesh()
        mesh.add_vertices(
            np.array(
                [[0, 0, 0], [1, 0, 0], [2, 0, 0], [4, 0, 0], [5, 0, 0]],
                dtype=np.float64,
            )
        )
        mesh.add_polygons(np.array([[0, 1], [1, 2], [3, 4]], dtype=np.uint32))
        layer = (
            hkw.layer(mesh)
            .mark(hkw.mark.Curve)
            .transform(hkw.transform.Compute(component="component"))
        )

        view = hkw.compiler.compile(layer, preserve_attributes=True)[0]
        component = view.data_frame.mesh.attribute("component")
        labels = np.asarray(component.data)

        assert component.element_type == lagrange.AttributeElement.Facet
        assert labels.shape == (3,)
        assert labels[0] == labels[1]
        assert labels[0] != labels[2]


class TestScale:
    def __apply_scale(
        self,
        df: hkw.dataframe.DataFrame,
        name: str,
        sc: hkw.scale.Scale,
        expected_result: npt.NDArray,
    ):
        mesh = df.mesh
        assert mesh.has_attribute(name)
        hkw.compiler.attribute.apply_scale(df, name, sc)

        assert mesh.has_attribute(name)
        data = mesh.attribute(name).data
        assert np.all(data == pytest.approx(expected_result))

    def test_uniform(self, triangle):
        mesh = triangle
        df = hkw.dataframe.DataFrame(mesh=mesh)
        sc = hkw.scale.Uniform(factor=2.0)
        name = "vertex_index"
        self.__apply_scale(df, name, sc, np.arange(3) * 2)

    def test_log(self, triangle):
        mesh = triangle
        df = hkw.dataframe.DataFrame(mesh=mesh)
        sc = hkw.scale.Log(base=np.e)
        name = "vertex_data"
        self.__apply_scale(df, name, sc, np.log([1, 2, 3]))

    def test_normalize(self, triangle):
        mesh = triangle
        df = hkw.dataframe.DataFrame(mesh=mesh)
        sc = hkw.scale.Normalize(range_min=0, range_max=1)
        self.__apply_scale(df, "vertex_data", sc, np.array([0, 0.5, 1]))

    def test_custom(self, triangle):
        mesh = triangle
        df = hkw.dataframe.DataFrame(mesh=mesh)
        sc = hkw.scale.Custom(function=lambda x: x**2)
        self.__apply_scale(df, "vertex_data", sc, np.array([1, 4, 9]))

    def test_affine_scaling(self, triangle):
        mesh = triangle
        df = hkw.dataframe.DataFrame(mesh=mesh)
        sc = hkw.scale.Affine(matrix=np.eye(3) * 2)
        self.__apply_scale(df, mesh.attr_name_vertex_to_position, sc, mesh.vertices * 2)

    def test_affine_translating(self, triangle):
        mesh = triangle
        df = hkw.dataframe.DataFrame(mesh=mesh)
        M = np.eye(4)
        translation = np.array([1, 1, 1])
        M[0:3, 3] = translation
        sc = hkw.scale.Affine(matrix=M)
        self.__apply_scale(
            df, mesh.attr_name_vertex_to_position, sc, mesh.vertices + translation
        )

    @pytest.mark.parametrize("shape", [(2, 2), (4, 3)])
    def test_affine_rejects_incompatible_matrix_shape(self, triangle, shape):
        mesh = triangle
        df = hkw.dataframe.DataFrame(mesh=mesh)

        with pytest.raises(ValueError, match="Affine matrix shape"):
            hkw.compiler.attribute.apply_scale(
                df,
                mesh.attr_name_vertex_to_position,
                hkw.scale.Affine(matrix=np.ones(shape)),
            )

    def test_offset(self, triangle):
        mesh = triangle
        df = hkw.dataframe.DataFrame(mesh=mesh)
        mesh.create_attribute(
            "offset",
            element=lagrange.AttributeElement.Vertex,
            usage=lagrange.AttributeUsage.Vector,
            initial_values=np.ones((triangle.num_vertices, 3)),
        )
        offset_attr = hkw.attribute(name="offset")
        sc = hkw.scale.Offset(offset=offset_attr)
        self.__apply_scale(df, mesh.attr_name_vertex_to_position, sc, mesh.vertices + 1)

    def test_offset_indexed_attribute(self, triangle):
        mesh = triangle
        df = hkw.dataframe.DataFrame(mesh=mesh)
        indices = mesh.facets.copy()
        target_values = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]])
        mesh.create_attribute(
            "target",
            element=lagrange.AttributeElement.Indexed,
            usage=lagrange.AttributeUsage.Vector,
            initial_values=target_values,
            initial_indices=indices,
        )
        mesh.create_attribute(
            "offset",
            element=lagrange.AttributeElement.Indexed,
            usage=lagrange.AttributeUsage.Vector,
            initial_values=np.ones_like(target_values),
            initial_indices=indices.copy(),
        )

        hkw.compiler.attribute.apply_scale(
            df, "target", hkw.scale.Offset(offset=hkw.attribute("offset"))
        )

        actual = mesh.indexed_attribute("target").values.data
        np.testing.assert_allclose(actual, target_values + 1.0)

    def test_offset_indexed_shared_value_splits_distinct_offsets(self, triangle):
        mesh = triangle
        df = hkw.dataframe.DataFrame(mesh=mesh)
        mesh.create_attribute(
            "target",
            element=lagrange.AttributeElement.Indexed,
            usage=lagrange.AttributeUsage.Vector,
            initial_values=np.array([[10.0, 0.0, 0.0]]),
            initial_indices=np.zeros_like(mesh.facets, dtype=np.uint32),
        )
        mesh.create_attribute(
            "offset",
            element=lagrange.AttributeElement.Indexed,
            usage=lagrange.AttributeUsage.Vector,
            initial_values=np.array(
                [[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0]]
            ),
            initial_indices=mesh.facets.copy(),
        )

        hkw.compiler.attribute.apply_scale(
            df, "target", hkw.scale.Offset(offset=hkw.attribute("offset"))
        )

        indexed = mesh.indexed_attribute("target")
        corner_values = np.asarray(indexed.values.data)[
            np.asarray(indexed.indices.data)
        ]
        np.testing.assert_allclose(
            corner_values,
            [[11.0, 0.0, 0.0], [12.0, 0.0, 0.0], [13.0, 0.0, 0.0]],
        )

    def test_indexed_integer_offset_preserves_scaled_fractions(self, triangle):
        mesh = triangle
        mesh.create_attribute(
            "target",
            element=lagrange.AttributeElement.Indexed,
            usage=lagrange.AttributeUsage.Scalar,
            initial_values=np.array([10], dtype=np.int32),
            initial_indices=np.zeros_like(mesh.facets, dtype=np.uint32),
        )
        mesh.create_attribute(
            "offset",
            element=lagrange.AttributeElement.Indexed,
            usage=lagrange.AttributeUsage.Scalar,
            initial_values=np.array([1, 3, 5], dtype=np.int32),
            initial_indices=mesh.facets.copy(),
        )

        hkw.compiler.attribute.apply_scale(
            hkw.dataframe.DataFrame(mesh=mesh),
            "target",
            hkw.scale.Offset(hkw.attribute("offset", scale=hkw.scale.Uniform(0.5))),
        )

        indexed = mesh.indexed_attribute("target")
        np.testing.assert_allclose(
            indexed.values.data[indexed.indices.data], [10.5, 11.5, 12.5]
        )
        np.testing.assert_array_equal(
            mesh.indexed_attribute("offset").values.data, [1, 3, 5]
        )

    def test_scaled_offset(self, triangle):
        mesh = triangle
        df = hkw.dataframe.DataFrame(mesh=mesh)
        mesh.create_attribute(
            "offset",
            element=lagrange.AttributeElement.Vertex,
            usage=lagrange.AttributeUsage.Vector,
            initial_values=np.ones((triangle.num_vertices, 3)),
        )
        uniform_scale = hkw.scale.Uniform(factor=2.0)
        offset_attr = hkw.attribute(name="offset", scale=uniform_scale)
        sc = hkw.scale.Offset(offset=offset_attr)
        self.__apply_scale(df, mesh.attr_name_vertex_to_position, sc, mesh.vertices + 2)
        np.testing.assert_allclose(mesh.attribute("offset").data, np.ones((3, 3)))

    def test_scaled_offset_reuse_does_not_mutate_source(self, triangle):
        mesh = triangle
        df = hkw.dataframe.DataFrame(mesh=mesh)
        offset_values = np.ones((triangle.num_vertices, 3))
        for name in ("offset", "target_a", "target_b"):
            mesh.create_attribute(
                name,
                element=lagrange.AttributeElement.Vertex,
                usage=lagrange.AttributeUsage.Vector,
                initial_values=(
                    offset_values.copy()
                    if name == "offset"
                    else np.zeros_like(offset_values)
                ),
            )
        scale = hkw.scale.Offset(
            offset=hkw.attribute("offset", scale=hkw.scale.Uniform(factor=2.0))
        )

        for name in ("target_a", "target_b"):
            hkw.compiler.attribute.apply_scale(df, name, scale)

        np.testing.assert_allclose(mesh.attribute("target_a").data, 2.0)
        np.testing.assert_allclose(mesh.attribute("target_b").data, 2.0)
        np.testing.assert_allclose(mesh.attribute("offset").data, offset_values)

    @pytest.mark.parametrize(
        ("target_indexed", "offset_indexed"), [(True, False), (False, True)]
    )
    def test_offset_rejects_mixed_indexed_storage(
        self, triangle, target_indexed, offset_indexed
    ):
        mesh = triangle
        df = hkw.dataframe.DataFrame(mesh=mesh)
        values = np.zeros((3, 3))
        indices = mesh.facets.copy()
        for name, indexed in (
            ("target", target_indexed),
            ("offset", offset_indexed),
        ):
            mesh.create_attribute(
                name,
                element=(
                    lagrange.AttributeElement.Indexed
                    if indexed
                    else lagrange.AttributeElement.Vertex
                ),
                usage=lagrange.AttributeUsage.Vector,
                initial_values=values if name == "target" else np.ones_like(values),
                **({"initial_indices": indices.copy()} if indexed else {}),
            )

        with pytest.raises(ValueError, match="same indexed or non-indexed storage"):
            hkw.compiler.attribute.apply_scale(
                df, "target", hkw.scale.Offset(offset=hkw.attribute("offset"))
            )


class TestTexture:
    def test_scalar_field(self, triangle):
        mesh = triangle
        df = hkw.dataframe.DataFrame(mesh=mesh)

        attr = hkw.attribute(name="vertex_data")
        tex = hkw.texture.ScalarField(data=attr)
        hkw.compiler.texture.apply_texture(df, tex)
        assert attr._internal_name is not None
        assert mesh.has_attribute(attr._internal_name)

        data = mesh.attribute(attr._internal_name).data
        assert data[0] == pytest.approx(0.0)
        assert data[1] == pytest.approx(0.5)
        assert data[2] == pytest.approx(1.0)

    def test_scalar_field_with_custom_colormap(self, triangle):
        mesh = triangle
        df = hkw.dataframe.DataFrame(mesh=mesh)
        attr = hkw.attribute(name="vertex_data")
        tex = hkw.texture.ScalarField(data=attr, colormap=["black", "white"])
        hkw.compiler.texture.apply_texture(df, tex)
        hkw.compiler.color.apply_colormap(df, tex)
        assert attr._internal_name is not None
        assert attr._internal_color_field is not None
        assert mesh.has_attribute(attr._internal_name)
        assert mesh.has_attribute(attr._internal_color_field)
        data = mesh.attribute(attr._internal_color_field).data
        assert np.allclose(data[:, 0], data[:, 1])
        assert np.allclose(data[:, 0], data[:, 2])
        assert not np.allclose(data[:, 0], 0)
        assert not np.allclose(data[:, 0], 1)

    def test_indexed_scalar_field_colormap_preserves_color_usage(self, triangle):
        mesh = triangle
        mesh.create_attribute(
            "indexed_data",
            element=lagrange.AttributeElement.Indexed,
            usage=lagrange.AttributeUsage.Scalar,
            initial_values=np.array([0.0, 0.5, 1.0]),
            initial_indices=mesh.facets,
        )
        df = hkw.dataframe.DataFrame(mesh=mesh)
        tex = hkw.texture.ScalarField(
            data=hkw.attribute("indexed_data"), colormap=["black", "white"]
        )

        hkw.compiler.texture.apply_texture(df, tex)
        hkw.compiler.color.apply_colormap(df, tex)

        assert tex.data._internal_color_field is not None
        color = mesh.indexed_attribute(tex.data._internal_color_field)
        assert color.usage == lagrange.AttributeUsage.Color
        assert color.values.num_channels == 3

    def test_scalar_field_with_domain(self):
        mesh = lagrange.SurfaceMesh()
        mesh.add_vertices(np.eye(3))
        mesh.create_attribute("vertex_data", initial_values=[0, 1, 2])

        df = hkw.dataframe.DataFrame(mesh=mesh)
        attr = hkw.attribute(name="vertex_data")
        tex = hkw.texture.ScalarField(data=attr, domain=[0, 1])
        hkw.compiler.texture.apply_texture(df, tex)

        assert attr._internal_name is not None
        assert mesh.has_attribute(attr._internal_name)
        scaled_data = mesh.attribute(attr._internal_name).data
        assert np.allclose(scaled_data, [0, 1, 1])

    def test_scalar_field_with_range(self):
        mesh = lagrange.SurfaceMesh()
        mesh.add_vertices(np.eye(3))
        mesh.create_attribute("vertex_data", initial_values=[0, 1, 2])

        df = hkw.dataframe.DataFrame(mesh=mesh)
        attr = hkw.attribute(name="vertex_data")
        tex = hkw.texture.ScalarField(data=attr, range=[0, 10])
        hkw.compiler.texture.apply_texture(df, tex)

        assert attr._internal_name is not None
        assert mesh.has_attribute(attr._internal_name)
        scaled_data = mesh.attribute(attr._internal_name).data
        assert np.allclose(scaled_data, [0, 5, 10])

    def test_scalar_field_with_both_domain_and_range(self):
        mesh = lagrange.SurfaceMesh()
        mesh.add_vertices(np.eye(3))
        mesh.create_attribute("vertex_data", initial_values=[0, 1, 2])

        df = hkw.dataframe.DataFrame(mesh=mesh)
        attr = hkw.attribute(name="vertex_data")
        tex = hkw.texture.ScalarField(data=attr, domain=[1, 2], range=[0, 10])
        hkw.compiler.texture.apply_texture(df, tex)

        assert attr._internal_name is not None
        assert mesh.has_attribute(attr._internal_name)
        scaled_data = mesh.attribute(attr._internal_name).data
        assert np.allclose(scaled_data, [0, 0, 10])

    def test_image(self, triangle):
        import tempfile

        with tempfile.NamedTemporaryFile(suffix=".png") as f:
            mesh = triangle
            df = hkw.dataframe.DataFrame(mesh=mesh)

            attr = hkw.attribute(name="uv")
            tex = hkw.texture.Image(uv=attr, filename=pathlib.Path(f.name))

            hkw.compiler.texture.apply_texture(df, tex)
            assert attr._internal_name is not None
            assert mesh.has_attribute(attr._internal_name)

    def test_image_with_scale(self, triangle):
        import tempfile

        with tempfile.NamedTemporaryFile(suffix=".png") as f:
            mesh = triangle
            df = hkw.dataframe.DataFrame(mesh=mesh)

            s = hkw.scale.Uniform(factor=2.0)
            attr = hkw.attribute(name="uv", scale=s)
            tex = hkw.texture.Image(uv=attr, filename=pathlib.Path(f.name))

            hkw.compiler.texture.apply_texture(df, tex)
            assert attr._internal_name is not None
            assert mesh.has_attribute(attr._internal_name)
            assert attr._internal_name != attr.name

    def test_checker_board(self, triangle):
        mesh = triangle
        df = hkw.dataframe.DataFrame(mesh=mesh)

        attr = hkw.attribute(name="uv")
        attr2 = hkw.attribute(name="vertex_data")
        tex = hkw.texture.Checkerboard(
            uv=attr,
            texture1=hkw.texture.ScalarField(data=attr),
            texture2=hkw.texture.ScalarField(data=attr2),
        )

        hkw.compiler.texture.apply_texture(df, tex)
        assert attr._internal_name is not None
        assert mesh.has_attribute(attr._internal_name)
        assert attr2._internal_name is not None
        assert mesh.has_attribute(attr2._internal_name)

    def test_isocontour(self, triangle):
        mesh = triangle
        df = hkw.dataframe.DataFrame(mesh=mesh)

        attr = hkw.attribute(name="vertex_index")
        tex = hkw.texture.Isocontour(
            data=attr,
            ratio=0.1,
            texture1=hkw.texture.Uniform(color=0.2),
            texture2=hkw.texture.ScalarField(data=attr),
        )
        hkw.compiler.texture.apply_texture(df, tex)

        assert attr._internal_name is not None
        assert mesh.has_attribute(attr._internal_name)

    def test_isocontour_indexed_scalar(self):
        # Regression: when the isocontour `data` is an *indexed* scalar
        # attribute, the generated UV must be built from the index buffer's
        # underlying array (``attr.indices.data``), not the IndexBuffer object.
        # The latter made ``create_attribute`` reject the indices.
        mesh = lagrange.SurfaceMesh()
        mesh.add_vertices(
            np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=np.float64)
        )
        mesh.add_triangles(np.array([[0, 1, 2], [0, 2, 3]], dtype=np.uint32))
        # 3 distinct corner values shared across 6 corners via an index buffer.
        scalar_values = np.array([0.0, 0.5, 1.0], dtype=np.float32)
        scalar_indices = np.array([0, 1, 2, 0, 2, 1], dtype=np.uint32)
        mesh.create_attribute(
            "iso_scalar",
            element=lagrange.AttributeElement.Indexed,
            usage=lagrange.AttributeUsage.Scalar,
            initial_values=scalar_values,
            initial_indices=scalar_indices,
        )
        df = hkw.dataframe.DataFrame(mesh=mesh)

        attr = hkw.attribute(name="iso_scalar")
        num_contours = 4
        tex = hkw.texture.Isocontour(
            data=attr,
            num_contours=num_contours,
            ratio=0.1,
            texture1=hkw.texture.Uniform(color=0.2),
            texture2=hkw.texture.Uniform(color=0.8),
        )
        hkw.compiler.texture.apply_texture(df, tex)

        uv_name = "_hakowan_isocontour_uv_generated_from_iso_scalar"
        assert mesh.has_attribute(uv_name)
        assert mesh.is_attribute_indexed(uv_name)
        uv = mesh.indexed_attribute(uv_name)
        # The generated UV reuses the scalar's index buffer verbatim.
        np.testing.assert_array_equal(
            np.asarray(uv.indices.data).reshape(-1), scalar_indices
        )
        # The U coordinate is the scalar scaled by the contour count.
        uv_values = np.asarray(uv.values.data).reshape(-1, 2)
        np.testing.assert_allclose(uv_values[:, 0], scalar_values * num_contours)


class TestBackSide:
    @staticmethod
    def _surface_mesh():
        mesh = lagrange.SurfaceMesh()
        mesh.add_vertices(np.eye(3))
        mesh.add_triangles(np.array([[0, 1, 2]], dtype=np.uint32))
        return mesh

    def test_back_side_texture_resolution(self):
        # Both the front and back ScalarField colors must be resolved into
        # distinct internal attributes on the compiled mesh.
        mesh = self._surface_mesh()
        mesh.create_attribute(
            "front_data",
            element=lagrange.AttributeElement.Vertex,
            usage=lagrange.AttributeUsage.Scalar,
            initial_values=np.array([0.0, 0.5, 1.0], dtype=np.float64),
        )
        mesh.create_attribute(
            "back_data",
            element=lagrange.AttributeElement.Vertex,
            usage=lagrange.AttributeUsage.Scalar,
            initial_values=np.array([1.0, 0.5, 0.0], dtype=np.float64),
        )
        front = hkw.material.Diffuse(
            reflectance=hkw.texture.ScalarField(data=hkw.attribute(name="front_data"))
        )
        front.back_side = hkw.material.Diffuse(
            reflectance=hkw.texture.ScalarField(data=hkw.attribute(name="back_data"))
        )
        layer = hkw.layer(mesh).mark(hkw.mark.Surface).channel(material=front)
        view = hkw.compiler.compile(layer)[0]

        out_mesh = view.data_frame.mesh
        front_attr = view.material_channel.reflectance.data
        back_attr = view.material_channel.back_side.reflectance.data
        assert front_attr._internal_name is not None
        assert back_attr._internal_name is not None
        assert front_attr._internal_name != back_attr._internal_name
        assert out_mesh.has_attribute(front_attr._internal_name)
        assert out_mesh.has_attribute(back_attr._internal_name)

    def test_back_side_recursion_ignored(self):
        mesh = self._surface_mesh()
        inner = hkw.material.Diffuse("green")
        inner.back_side = hkw.material.Diffuse("yellow")
        front = hkw.material.Diffuse("red", back_side=inner)
        layer = hkw.layer(mesh).mark(hkw.mark.Surface).channel(material=front)
        view = hkw.compiler.compile(layer)[0]
        assert view.material_channel.back_side is not None
        assert view.material_channel.back_side.back_side is None

    def test_back_side_dropped_on_point_mark(self):
        mesh = self._surface_mesh()
        front = hkw.material.Diffuse("red", back_side=hkw.material.Diffuse("blue"))
        layer = hkw.layer(mesh).mark(hkw.mark.Point).channel(material=front)
        view = hkw.compiler.compile(layer)[0]
        assert view.material_channel.back_side is None

    @staticmethod
    def _world_bbox(view) -> tuple[npt.NDArray, npt.NDArray]:
        """Bounding box of a view in final scene space (global transform applied)."""
        vertices = np.asarray(view.data_frame.mesh.vertices)
        g = view.global_transform
        world = (g[:3, :3] @ vertices.T).T + g[:3, 3]
        return world.min(axis=0), world.max(axis=0)

    @staticmethod
    def _world_radius(view, center) -> float:
        """True geometry radius about ``center`` in final scene space."""
        vertices = np.asarray(view.data_frame.mesh.vertices)
        g = view.global_transform
        world = (g[:3, :3] @ vertices.T).T + g[:3, 3]
        return float(np.sqrt(((world - center) ** 2).sum(axis=1)).max())

    def test_overlay_views_overlap(self):
        import lagrange.primitive as prim

        a = hkw.layer(prim.generate_sphere()).mark(hkw.mark.Surface)
        b = hkw.layer(prim.generate_rounded_cube()).mark(hkw.mark.Surface)
        scene = hkw.compiler.compile(a + b)
        assert len(scene) == 2
        (mn0, mx0), (mn1, mx1) = self._world_bbox(scene[0]), self._world_bbox(scene[1])
        # `+` overlays in the same coordinate space: bboxes overlap in X.
        assert mn0[0] < mx1[0] and mn1[0] < mx0[0]

    def test_juxtapose_places_cells_side_by_side(self):
        import lagrange.primitive as prim

        a = hkw.layer(prim.generate_sphere()).mark(hkw.mark.Surface)
        b = hkw.layer(prim.generate_rounded_cube()).mark(hkw.mark.Surface)
        scene = hkw.compiler.compile(a | b)
        assert len(scene) == 2
        # Each view sits in its own juxtaposition cell.
        assert scene[0]._layout_cell != scene[1]._layout_cell

        (mn0, mx0), (mn1, mx1) = self._world_bbox(scene[0]), self._world_bbox(scene[1])
        # Cells are disjoint along the layout axis (X by default).
        assert mx0[0] <= mn1[0] + 1e-9 or mx1[0] <= mn0[0] + 1e-9
        # True scale is preserved: the sphere (extent 2) is ~2x the cube (extent 1).
        sphere_ext = mx0[0] - mn0[0]
        cube_ext = mx1[0] - mn1[0]
        assert sphere_ext == pytest.approx(2 * cube_ext, rel=0.05)
        # The whole arrangement is still centred and fits the unit sphere.
        all_min = np.minimum(mn0, mn1)
        all_max = np.maximum(mx0, mx1)
        assert np.allclose((all_min + all_max) / 2, 0, atol=1e-9)
        assert np.linalg.norm(all_max - all_min) == pytest.approx(2.0)

    def test_juxtapose_bounding_spheres_disjoint(self):
        # Cells must be spaced so their geometry bounding spheres (about each
        # cell's rotation centre) are disjoint, guaranteeing no overlap under
        # arbitrary per-cell rotation in the interactive viewer. The radius is
        # the true max-vertex distance, not the looser bbox half-diagonal.
        import lagrange.primitive as prim

        a = hkw.layer(prim.generate_sphere()).mark(hkw.mark.Surface)
        b = hkw.layer(prim.generate_rounded_cube()).mark(hkw.mark.Surface)
        scene = hkw.compiler.compile(a | b)
        (mn0, mx0), (mn1, mx1) = self._world_bbox(scene[0]), self._world_bbox(scene[1])
        c0, c1 = (mn0 + mx0) / 2, (mn1 + mx1) / 2
        r0, r1 = self._world_radius(scene[0], c0), self._world_radius(scene[1], c1)
        assert np.linalg.norm(c1 - c0) >= r0 + r1

    def test_juxtapose_normalize_equalizes_cells(self):
        # `normalize` scales each cell to equal bounding-sphere radius (the same
        # size metric used for spacing), not equal bbox diagonal.
        import lagrange.primitive as prim

        a = hkw.layer(prim.generate_sphere()).mark(hkw.mark.Surface)
        b = hkw.layer(prim.generate_rounded_cube()).mark(hkw.mark.Surface)
        scene = hkw.compiler.compile(a.juxtapose(b, normalize=True))
        (mn0, mx0), (mn1, mx1) = self._world_bbox(scene[0]), self._world_bbox(scene[1])
        c0, c1 = (mn0 + mx0) / 2, (mn1 + mx1) / 2
        r0 = self._world_radius(scene[0], c0)
        r1 = self._world_radius(scene[1], c1)
        assert r0 == pytest.approx(r1)

    def test_juxtapose_axis_y(self):
        import lagrange.primitive as prim

        a = hkw.layer(prim.generate_sphere()).mark(hkw.mark.Surface)
        b = hkw.layer(prim.generate_rounded_cube()).mark(hkw.mark.Surface)
        scene = hkw.compiler.compile(a.juxtapose(b, axis="y"))
        (mn0, mx0), (mn1, mx1) = self._world_bbox(scene[0]), self._world_bbox(scene[1])
        # Disjoint along Y, overlapping in X.
        assert mx0[1] <= mn1[1] + 1e-9 or mx1[1] <= mn0[1] + 1e-9
        assert mn0[0] < mx1[0] and mn1[0] < mx0[0]

    def test_and_operator_stacks_vertically(self):
        # `&` is the vertical analogue of `|`: cells disjoint along Y.
        import lagrange.primitive as prim

        a = hkw.layer(prim.generate_sphere()).mark(hkw.mark.Surface)
        b = hkw.layer(prim.generate_rounded_cube()).mark(hkw.mark.Surface)
        scene = hkw.compiler.compile(a & b)
        (mn0, mx0), (mn1, mx1) = self._world_bbox(scene[0]), self._world_bbox(scene[1])
        assert mx0[1] <= mn1[1] + 1e-9 or mx1[1] <= mn0[1] + 1e-9
        assert mn0[0] < mx1[0] and mn1[0] < mx0[0]

    def test_nested_layout_forms_grid(self):
        # Mixed `|` / `&` nest into a true 2-D grid: each layout node lays out its
        # direct children along its own axis.
        import lagrange.primitive as prim

        def sphere():
            return hkw.layer(prim.generate_sphere()).mark(hkw.mark.Surface)

        def center(view):
            mn, mx = self._world_bbox(view)
            return (mn + mx) / 2

        # (a | b) & c : a, b in a row; that row stacked with c.
        a, b, c = sphere(), sphere(), sphere()
        ca, cb, cc = (center(v) for v in hkw.compiler.compile((a | b) & c))
        assert abs(ca[0] - cb[0]) > 0.1  # a, b separated in X
        assert ca[1] == pytest.approx(cb[1])  # a, b on the same row (Y)
        assert abs(cc[1] - ca[1]) > 0.1  # c on a different row
        assert cc[0] == pytest.approx((ca[0] + cb[0]) / 2)  # c centred over the row

        # (a | b) & (c | d) : 2x2 grid -> exactly two distinct X and two distinct Y.
        a, b, c, d = sphere(), sphere(), sphere(), sphere()
        pts = [center(v) for v in hkw.compiler.compile((a | b) & (c | d))]
        xs = {round(float(p[0]), 5) for p in pts}
        ys = {round(float(p[1]), 5) for p in pts}
        assert len(xs) == 2 and len(ys) == 2
