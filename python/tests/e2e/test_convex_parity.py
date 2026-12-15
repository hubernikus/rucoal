"""Convex hulls, neighbours and mass properties of Convex match coal.

Hulls may order vertices and planes differently and triangulate coplanar faces
differently, so they are compared as sets.
"""

import itertools
from types import ModuleType

import numpy as np
import pytest
from _parity import ANALYTIC_TOL_M, REF, Obj, close, same_point_sets


def clouds() -> dict[str, np.ndarray]:
    """Seeded inputs: degenerate (coplanar, collinear, duplicate points) and random."""
    rng = np.random.default_rng(11)
    sphere = rng.normal(size=(45, 3))
    cube = np.array(list(itertools.product([-0.5, 0.5], repeat=3)))
    return {
        "cube_extra": np.vstack([cube, [[0, 0, 0.5], [0.5, 0, 0.5], [0, 0, 0], [0.5, 0.1, 0.2]]]),
        "duplicates": np.vstack([cube, cube[:4], [[0.1, 0.1, 0.1]]]),
        "sphere": 0.3 * sphere / np.linalg.norm(sphere, axis=1, keepdims=True),
        "cloud": rng.uniform(-0.4, 0.4, size=(40, 3)),
    }


CLOUDS = clouds()


def hull(m: ModuleType, points: np.ndarray, keep: bool) -> Obj:  # noqa: FBT001 -- mirrors coal's convexHull
    """Hull of points by module m."""
    point_list = getattr(m, "StdVec_Vec3s", list)()
    for p in points:
        point_list.append(np.asarray(p, dtype=float))
    return m.ConvexBase.convexHull(point_list, keep, None)


def edges(h: Obj) -> set[tuple[tuple[float, ...], tuple[float, ...]]]:
    """Neighbour pairs as vertex coordinates."""
    pts = np.asarray(h.points())
    return {(tuple(pts[i]), tuple(pts[j])) for i in range(h.num_points) for j in h.neighbors(i)}


def planes(h: Obj) -> list[np.ndarray]:
    """Return the normal and offset of every face plane."""
    return list(np.c_[np.asarray(h.normals()), np.asarray(h.offsets())])


@pytest.mark.parametrize("keep", [False, True])
@pytest.mark.parametrize("name", CLOUDS)
def test_convex_hull(impl: ModuleType, name: str, keep: bool) -> None:  # noqa: FBT001 -- parameter
    """Same vertices, face planes and (where unique) neighbours as coal's Qhull hull."""
    ref, got = hull(REF, CLOUDS[name], keep), hull(impl, CLOUDS[name], keep)
    assert type(got).__name__ == type(ref).__name__
    same_point_sets(list(np.asarray(ref.points())), list(got.points()), ANALYTIC_TOL_M, "points")
    close(ref.center, got.center, ANALYTIC_TOL_M, "center")
    assert got.num_normals_and_offsets == ref.num_normals_and_offsets
    same_point_sets(planes(ref), planes(got), ANALYTIC_TOL_M, "planes")
    # Neighbours of triangulated coplanar faces depend on the triangulation.
    if not keep or name in {"sphere", "cloud"}:
        assert edges(got) == edges(ref)
    if keep:
        assert got.num_polygons == ref.num_polygons
        for prop in ["computeVolume", "computeCOM", "computeMomentofInertia"]:
            close(getattr(ref, prop)(), getattr(got, prop)(), ANALYTIC_TOL_M, prop)


def test_convex_from_triangles(impl: ModuleType) -> None:
    """Convex built from points and triangles: neighbours, centre and mass properties."""
    points = np.array([[0.1, 0, 0], [1.2, 0.1, 0], [0, 0.9, 0.2], [0.3, 0.2, 1.1]])
    tris = [(0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)]
    shapes = []
    for m in (REF, impl):
        point_list = getattr(m, "StdVec_Vec3s", list)()
        tri_list = getattr(m, "StdVec_Triangle", list)()
        for p in points:
            point_list.append(p)
        for t in tris:
            tri_list.append(m.Triangle(*t))
        shapes.append(m.Convex(point_list, tri_list))
    ref, got = shapes
    for i in range(4):
        assert got.neighbors(i) == ref.neighbors(i)
    close(ref.center, got.center, ANALYTIC_TOL_M, "center")
    for prop in [
        "computeVolume",
        "computeCOM",
        "computeMomentofInertia",
        "computeMomentofInertiaRelatedToCOM",
    ]:
        close(getattr(ref, prop)(), getattr(got, prop)(), ANALYTIC_TOL_M, prop)
