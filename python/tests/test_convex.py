"""Bindings of ConvexBase and Convex."""

import itertools
import pickle

import numpy as np
import pytest

import rucoal

CUBE = [list(c) for c in itertools.product([-1.0, 1.0], repeat=3)]
TETRA = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
TETRA_TRIS = [(0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)]
KEEP, MERGE = True, False
CUBE_TRIANGLES, CUBE_FACES, CUBE_VERTEX_DEGREE = 12, 6, 3


def tetra() -> rucoal.Convex:
    """Return the unit corner tetrahedron with outward triangles."""
    return rucoal.Convex(TETRA, [rucoal.Triangle(*t) for t in TETRA_TRIS])


def test_convex_from_triangles() -> None:
    """Points, polygons, neighbours and mass properties of a tetrahedron."""
    c = tetra()
    assert isinstance(c, rucoal.ConvexBase)
    assert isinstance(c, rucoal.ShapeBase)
    assert (c.num_points, c.num_polygons, c.num_normals_and_offsets) == (4, 4, 0)
    assert c.getNodeType() == rucoal.NODE_TYPE.GEOM_CONVEX
    np.testing.assert_array_equal(c.points(), TETRA)
    np.testing.assert_array_equal(c.point(3), TETRA[3])
    np.testing.assert_allclose(c.center, [0.25] * 3)
    assert [c.polygons(1)[k] for k in range(3)] == [0, 1, 3]
    assert c.neighbors(0) == [1, 2, 3]
    assert c.normals() == []
    assert c.computeVolume() == pytest.approx(1 / 6)
    np.testing.assert_allclose(c.computeCOM(), [0.25] * 3)
    inertia = np.asarray(c.computeMomentofInertiaRelatedToCOM())
    np.testing.assert_allclose(inertia, inertia.T)


def test_convex_copy_and_clone() -> None:
    """Copies and clones keep the class and the data."""
    c = tetra()
    c.setSweptSphereRadius(0.1)
    for copy in (rucoal.Convex(c), c.clone()):
        assert type(copy) is rucoal.Convex
        assert copy.points() == c.points()
        assert copy.getSweptSphereRadius() == pytest.approx(0.1)


def test_default_convex_is_empty() -> None:
    """A default Convex has nothing and zero mass properties."""
    c = rucoal.Convex()
    assert (c.num_points, c.num_polygons) == (0, 0)
    assert c.points() == []
    assert c.computeVolume() == 0.0


def test_index_errors() -> None:
    """Out-of-range indices raise IndexError, bad polygons ValueError."""
    c = tetra()
    for get in (c.point, c.neighbors, c.polygons, c.normal, c.offset):
        with pytest.raises(IndexError):
            get(4)
    with pytest.raises(ValueError, match="out of range"):
        rucoal.Convex(TETRA, [rucoal.Triangle(0, 1, 9)])
    with pytest.raises(TypeError):
        rucoal.Convex(1, 2, 3)  # ty: ignore[invalid-argument-type] -- no such overload


def test_points_by_index_is_deprecated() -> None:
    """points(i) warns like coal's deprecated overload."""
    with pytest.warns(DeprecationWarning, match="deprecated"):
        assert tetra().points(1) == TETRA[1]  # ty: ignore[deprecated] -- tests the deprecated overload


def test_convex_hull_types() -> None:
    """ConvexBase.convexHull returns a Convex with triangles, else a ConvexBase."""
    with_triangles = rucoal.ConvexBase.convexHull(CUBE, KEEP)
    assert type(with_triangles) is rucoal.Convex
    assert with_triangles.num_polygons == CUBE_TRIANGLES
    assert with_triangles.computeVolume() == pytest.approx(8.0)
    merged = rucoal.ConvexBase.convexHull(CUBE, MERGE, None)
    assert type(merged) is rucoal.ConvexBase
    assert merged.num_normals_and_offsets == CUBE_FACES
    assert len(merged.offsets()) == CUBE_FACES
    assert merged.offset(0) == pytest.approx(-1.0)
    assert np.linalg.norm(merged.normal(0)) == pytest.approx(1.0)
    assert all(len(merged.neighbors(i)) == CUBE_VERTEX_DEGREE for i in range(8))
    assert merged.computeVolume() == 0.0
    assert np.isnan(merged.computeMomentofInertia()).all()
    assert type(merged.clone()) is rucoal.ConvexBase


def test_convex_hull_errors() -> None:
    """Too few points, flat input and triangles without Qt raise ValueError."""
    with pytest.raises(ValueError, match="less than 4 points"):
        rucoal.ConvexBase.convexHull(CUBE[:3], MERGE)
    with pytest.raises(ValueError, match="Qhull failed"):
        rucoal.ConvexBase.convexHull(CUBE[:4], MERGE)
    with pytest.raises(ValueError, match="Qt"):
        rucoal.ConvexBase.convexHull(CUBE, KEEP, "")


def test_equality() -> None:
    """Convexes with the same data are equal; other shapes are not."""
    assert tetra() == tetra()
    assert tetra() != rucoal.Convex()
    assert tetra() != rucoal.Sphere(1.0)


def test_pickle_round_trip() -> None:
    """A pickled Convex comes back equal, with its polygons."""
    c = tetra()
    c.setSweptSphereRadius(0.05)
    copy = pickle.loads(pickle.dumps(c))  # noqa: S301 -- data pickled here
    assert type(copy) is rucoal.Convex
    assert copy == c
    assert copy.num_polygons == c.num_polygons
    assert copy.getSweptSphereRadius() == pytest.approx(0.05)


def test_empty_convex_raises_in_queries() -> None:
    """Queries on a convex without points raise ValueError instead of reading no vertex."""
    empty, sphere, tf = rucoal.Convex(), rucoal.Sphere(1.0), rucoal.Transform3s()
    for a, b in [(empty, sphere), (sphere, empty)]:
        with pytest.raises(ValueError, match="no points"):
            rucoal.collide(a, tf, b, tf, rucoal.CollisionRequest(), rucoal.CollisionResult())
        with pytest.raises(ValueError, match="no points"):
            rucoal.distance(a, tf, b, tf, rucoal.DistanceRequest(), rucoal.DistanceResult())
        with pytest.raises(ValueError, match="no points"):
            rucoal.MinkowskiDiff().set(a, b)
