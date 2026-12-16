"""BVH model bindings: building, replacing, convex representations, pickling and loading."""

import pickle
from pathlib import Path

import numpy as np
import pytest

import rucoal

TETRA_V = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
TETRA_T = [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]]
OK = 0
INCORRECT_DATA = -7
TETRA_NODES = 7


def tetra[T: rucoal.BVHModelBase](cls: type[T]) -> T:
    """Return a built tetrahedron."""
    m = cls()
    assert m.beginModel(len(TETRA_T), len(TETRA_V)) == OK
    assert m.addVertices(TETRA_V.tolist()) == OK
    assert m.addTriangles(TETRA_T) == OK
    assert m.endModel() == OK
    return m


@pytest.mark.parametrize("cls", [rucoal.BVHModelOBB, rucoal.BVHModelOBBRSS])
def test_build(cls: type[rucoal.BVHModelBase]) -> None:
    """A built model has its vertices, triangles, nodes and types."""
    m = tetra(cls)
    assert m.build_state == rucoal.BVHBuildState.BVH_BUILD_STATE_PROCESSED
    assert m.getModelType() == rucoal.BVHModelType.BVH_MODEL_TRIANGLES
    assert m.getObjectType() == rucoal.OBJECT_TYPE.OT_BVH
    assert (m.num_vertices, m.num_tris, m.getNumBVs()) == (4, 4, TETRA_NODES)
    assert np.array_equal(m.vertices(), TETRA_V)
    assert m.vertex(3) == [0.0, 0.0, 1.0]
    assert [m.tri_indices(1)[k] for k in range(3)] == [0, 1, 3]
    assert m.memUsage(msg=False) > 0
    assert m.computeVolume() == pytest.approx(1 / 6)
    with pytest.raises(IndexError):
        m.vertex(4)
    with pytest.deprecated_call():
        assert m.vertices(1) == [1.0, 0.0, 0.0]  # ty: ignore[deprecated] -- the warning under test


def test_steps_return_error_codes() -> None:
    """Steps out of order return a negative code instead of raising."""
    m = rucoal.BVHModelOBB()
    assert m.endModel() < 0
    assert m.addVertex([0.0, 0.0, 0.0]) < 0
    m = tetra(rucoal.BVHModelOBBRSS)
    assert m.addTriangle([0, 0, 0], [1, 0, 0], [0, 1, 0]) < 0
    assert m.beginReplaceModel() == OK
    assert m.replaceVertex([0.0, 0.0, 0.0]) == OK
    assert m.endReplaceModel() < 0


def test_sub_models_and_point_clouds() -> None:
    """Sub-models of triangles or bare points, the latter making a point cloud."""
    m = rucoal.BVHModelOBBRSS()
    m.beginModel()
    assert m.addSubModel(TETRA_V.tolist(), [rucoal.Triangle(*t) for t in TETRA_T]) == OK
    assert m.endModel() == OK
    assert m.num_tris == len(TETRA_T)
    cloud = rucoal.BVHModelOBB()
    cloud.beginModel()
    cloud.addSubModel(TETRA_V.tolist())
    cloud.endModel()
    assert cloud.getModelType() == rucoal.BVHModelType.BVH_MODEL_POINTCLOUD
    assert cloud.getNumBVs() == TETRA_NODES


def test_numpy_arrays_build_as_lists() -> None:
    """Numpy arrays give the same model and the same errors as nested lists."""
    from_lists = tetra(rucoal.BVHModelOBBRSS)
    m = rucoal.BVHModelOBBRSS()
    m.beginModel()
    assert m.addVertices(TETRA_V) == OK
    assert m.addTriangles(np.array(TETRA_T)) == OK
    assert m.endModel() == OK
    assert m == from_lists
    m = rucoal.BVHModelOBBRSS()
    m.beginModel()
    assert m.addSubModel(np.asfortranarray(TETRA_V), np.array(TETRA_T, dtype=np.int32)) == OK
    assert m.endModel() == OK
    assert m == from_lists
    m.beginReplaceModel()
    assert m.replaceSubModel(TETRA_V.astype(np.float32)) == OK
    with pytest.raises(OverflowError):
        m.addTriangles(np.array(TETRA_T) - 1)
    with pytest.raises(TypeError):
        m.addTriangles(np.array(TETRA_T, dtype=float))
    with pytest.raises(TypeError, match="'ps'"):
        m.addVertices(TETRA_V.ravel())
    with pytest.raises(NotImplementedError):
        m.addVertices(memoryview(TETRA_V))
    with pytest.raises(ValueError, match="length 3"):
        m.addVertices(np.zeros((2, 4)))


def test_non_native_byte_order_arrays_build_as_lists() -> None:
    """Byte-swapped numpy arrays give the same model as nested lists."""
    m = rucoal.BVHModelOBBRSS()
    m.beginModel()
    assert m.addSubModel(TETRA_V.astype(">f8"), np.array(TETRA_T, dtype=">i8")) == OK
    assert m.endModel() == OK
    assert m == tetra(rucoal.BVHModelOBBRSS)


def test_replace_and_local_aabb() -> None:
    """Replaced vertices move the local AABB."""
    m = tetra(rucoal.BVHModelOBBRSS)
    assert m.beginReplaceModel() == OK
    assert m.replaceSubModel((TETRA_V * 2.0).tolist()) == OK
    assert m.endReplaceModel(refit=True, bottomup=False) == OK
    m.computeLocalAABB()
    assert m.aabb_local.max_ == [2.0, 2.0, 2.0]
    assert m.aabb_center == [1.0, 1.0, 1.0]
    m.aabb_local = rucoal.AABB([0.0, 0.0, 0.0], [1.0, 1.0, 1.0])
    assert m.aabb_local.max_ == [1.0, 1.0, 1.0]


def test_convex_representations() -> None:
    """The mesh as a Convex, or its hull without triangles as a ConvexBase."""
    m = tetra(rucoal.BVHModelOBBRSS)
    assert m.convex is None
    m.buildConvexRepresentation(share_memory=False)
    assert isinstance(m.convex, rucoal.Convex)
    assert m.convex.num_points == len(TETRA_V)
    assert m.buildConvexHull(keepTriangle=False)
    assert type(m.convex) is rucoal.ConvexBase


def test_copies_and_clones() -> None:
    """Copies and clones are equal, independent and of the same class."""
    m = tetra(rucoal.BVHModelOBB)
    copy = rucoal.BVHModelOBB(m)
    clone = m.clone()
    assert type(clone) is rucoal.BVHModelOBB
    assert copy == m
    assert clone == m
    clone.makeParentRelative()
    assert clone != m
    with pytest.raises(TypeError):
        rucoal.BVHModelOBBRSS(m)
    with pytest.raises(TypeError):
        rucoal.BVHModelBase()


@pytest.mark.parametrize("cls", [rucoal.BVHModelOBB, rucoal.BVHModelOBBRSS])
def test_pickle_round_trip(cls: type[rucoal.BVHModelBase]) -> None:
    """A pickled model comes back equal and of its class."""
    m = tetra(cls)
    back = pickle.loads(pickle.dumps(m))  # noqa: S301 -- data pickled here
    assert type(back) is cls
    assert back == m
    assert back.getNumBVs() == m.getNumBVs()


def test_mesh_loaders_build_models(tmp_path: Path) -> None:
    """Loaders return a model of their bounding volume type, scaled per axis."""
    path = tmp_path / "t.obj"
    path.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")
    m = rucoal.MeshLoader().load(str(path), [2.0, 1.0, 1.0])
    assert type(m) is rucoal.BVHModelOBBRSS
    assert m.vertex(1) == [2.0, 0.0, 0.0]
    aabb = rucoal.MeshLoader(rucoal.NODE_TYPE.BV_AABB).load(path)
    assert type(aabb) is rucoal.BVHModelBase
    assert aabb.getNodeType() == rucoal.NODE_TYPE.BV_AABB
    cached = rucoal.CachedMeshLoader(rucoal.NODE_TYPE.BV_OBB)
    assert cached.load(path) == cached.load(path)
    with pytest.raises(ValueError, match="Could not load resource"):
        rucoal.MeshLoader().load(tmp_path / "missing.obj")
    with pytest.raises(ValueError, match="Unhandled"):
        rucoal.MeshLoader(rucoal.NODE_TYPE.GEOM_BOX).load(path)


@pytest.mark.parametrize("cls", [rucoal.BVHModelOBB, rucoal.BVHModelOBBRSS])
def test_triangles_indexing_missing_vertices(cls: type[rucoal.BVHModelBase]) -> None:
    """Building fails with BVH_ERR_INCORRECT_DATA; the unbuilt model raises in queries."""
    m = cls()
    assert m.beginModel() == OK
    assert m.addVertices(TETRA_V[:3].tolist()) == OK
    assert m.addTriangles([[0, 1, 3]]) == OK
    assert m.endModel() == INCORRECT_DATA
    assert m.build_state == rucoal.BVHBuildState.BVH_BUILD_STATE_BEGUN
    assert m.computeVolume() == 0.0
    tf = rucoal.Transform3s()
    with pytest.raises(ValueError, match="not built"):
        rucoal.collide(
            m, tf, rucoal.Sphere(1.0), tf, rucoal.CollisionRequest(), rucoal.CollisionResult()
        )
    with pytest.raises(ValueError, match="not built"):
        rucoal.distance(
            rucoal.Sphere(1.0), tf, m, tf, rucoal.DistanceRequest(), rucoal.DistanceResult()
        )


def test_unbuilt_model_raises_in_queries() -> None:
    """Triangles without a built hierarchy raise ValueError in queries."""
    m = rucoal.BVHModelOBBRSS()
    assert m.beginModel() == OK
    assert m.addSubModel(TETRA_V.tolist(), TETRA_T) == OK
    tf, sphere = rucoal.Transform3s(), rucoal.Sphere(1.0)
    with pytest.raises(ValueError, match="not built"):
        rucoal.collide(sphere, tf, m, tf, rucoal.CollisionRequest(), rucoal.CollisionResult())
    with pytest.raises(ValueError, match="not built"):
        rucoal.ComputeDistance(m, sphere)
