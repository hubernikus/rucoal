"""M2: triangle meshes as BVHModel, mesh-mesh and mesh-shape queries match coal."""

import itertools
from types import ModuleType

import numpy as np
import pytest
from _parity import (
    ANALYTIC_TOL_M,
    REF,
    SHAPES,
    Obj,
    close,
    collision,
    gjk_tol,
    point_tol,
    random_rotation,
    signed_distance,
    transform,
    unit,
)

Mesh = tuple[np.ndarray, np.ndarray]


def box_mesh() -> Mesh:
    """Box 0.6 x 0.4 x 0.5 m with outward triangles."""
    v = np.array(list(itertools.product([-0.3, 0.3], [-0.2, 0.2], [-0.25, 0.25])), dtype=float)
    t = [
        [0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
        [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3],
    ]  # fmt: skip
    return v, np.array(t)


ICOSAHEDRON_FACES = [
    [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4],
    [11, 10, 2], [10, 7, 6], [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8],
    [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
]  # fmt: skip


def icosphere(radius: float = 0.35) -> Mesh:
    """Icosahedron subdivided once: 42 vertices, 80 triangles."""
    p = (1 + 5**0.5) / 2
    corners = [[-1, p, 0], [1, p, 0], [-1, -p, 0], [1, -p, 0], [0, -1, p], [0, 1, p]]
    corners += [[0, -1, -p], [0, 1, -p], [p, 0, -1], [p, 0, 1], [-p, 0, -1], [-p, 0, 1]]
    verts = [unit(np.array(v, dtype=float)) for v in corners]
    faces = ICOSAHEDRON_FACES
    midpoints: dict[tuple[int, int], int] = {}

    def middle(i: int, j: int) -> int:
        key = (min(i, j), max(i, j))
        if key not in midpoints:
            verts.append(unit(verts[i] + verts[j]))
            midpoints[key] = len(verts) - 1
        return midpoints[key]

    tris = []
    for a, b, c in faces:
        ab, bc, ca = middle(a, b), middle(b, c), middle(c, a)
        tris += [[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]]
    return radius * np.array(verts), np.array(tris)


def torus(major: float = 0.35, minor: float = 0.1, n: int = 12, k: int = 6) -> Mesh:
    """Non-convex torus around z: n x k quads split into triangles."""
    u, w = np.meshgrid(np.arange(n) * 2 * np.pi / n, np.arange(k) * 2 * np.pi / k, indexing="ij")
    ring = major + minor * np.cos(w)
    verts = np.stack([ring * np.cos(u), ring * np.sin(u), minor * np.sin(w)], -1).reshape(-1, 3)
    tris = []
    for i, j in itertools.product(range(n), range(k)):
        a, b = i * k + j, ((i + 1) % n) * k + j
        c, d = ((i + 1) % n) * k + (j + 1) % k, i * k + (j + 1) % k
        tris += [[a, b, c], [a, c, d]]
    return verts, np.array(tris)


MESHES = {"box": box_mesh(), "icosphere": icosphere(), "torus": torus()}
BV_TYPES = ["BVHModelOBBRSS", "BVHModelOBB"]


def bvh(m: ModuleType, bv: str, mesh: str) -> Obj:
    """BVHModel of module m built from one of the test meshes."""
    verts, tris = MESHES[mesh]
    model = getattr(m, bv)()
    model.beginModel(len(tris), len(verts))
    model.addVertices(verts)
    model.addTriangles(tris)
    model.endModel()
    return model


@pytest.mark.parametrize("bv", BV_TYPES)
@pytest.mark.parametrize("mesh", MESHES)
def test_build(impl: ModuleType, bv: str, mesh: str) -> None:
    """Built model has coal's counts, BV tree size, AABB and mass properties."""
    ref, got = bvh(REF, bv, mesh), bvh(impl, bv, mesh)
    for field in ["num_vertices", "num_tris", "build_state"]:
        close(getattr(ref, field), getattr(got, field), 0.0, field)
    close(ref.getNumBVs(), got.getNumBVs(), 0.0, "BV count")
    close(ref.getNodeType(), got.getNodeType(), 0.0, "node type")
    close(ref.getModelType(), got.getModelType(), 0.0, "model type")
    close(ref.vertices(), got.vertices(), 0.0, "vertices")
    ref.computeLocalAABB()
    got.computeLocalAABB()
    close(ref.aabb_local.min_, got.aabb_local.min_, ANALYTIC_TOL_M, "aabb min")
    close(ref.aabb_local.max_, got.aabb_local.max_, ANALYTIC_TOL_M, "aabb max")
    close(ref.aabb_radius, got.aabb_radius, ANALYTIC_TOL_M, "aabb radius")
    # Sums over triangles: rounding grows with the triangle count only.
    for prop in ["computeVolume", "computeCOM", "computeMomentofInertiaRelatedToCOM"]:
        close(getattr(ref, prop)(), getattr(got, prop)(), ANALYTIC_TOL_M, prop)


def poses(seed: int, count: int, spread: float) -> list[tuple[np.ndarray, np.ndarray]]:
    """Seeded random rotations and translations within spread metres."""
    rng = np.random.default_rng(seed)
    return [(random_rotation(rng), rng.uniform(-spread, spread, 3)) for _ in range(count)]


# Spread 0.6 m against shapes about 0.7 m across gives both hits and misses.
MESH_PAIRS = [("icosphere", "torus"), ("box", "torus"), ("torus", "torus"), ("box", "icosphere")]


def compare_contacts(ref: Obj, got: Obj, what: str) -> None:
    """Assert the same contacts by triangle pair, each with coal's depth and normal."""
    by_pair = [{(c.b1, c.b2): c for c in res.getContacts()} for res in (ref, got)]
    tol = gjk_tol(REF.CollisionRequest())
    # The set of intersecting triangle pairs is unique; the order of contacts is not.
    assert by_pair[1].keys() == by_pair[0].keys(), what
    for key, c_ref in by_pair[0].items():
        c_got = by_pair[1][key]
        close(c_ref.penetration_depth, c_got.penetration_depth, tol, f"{what} {key} depth")
        close(c_ref.normal, c_got.normal, point_tol(tol), f"{what} {key} normal")


@pytest.mark.parametrize("bv", BV_TYPES)
@pytest.mark.parametrize("pair", MESH_PAIRS, ids="-".join)
def test_mesh_mesh_collide(impl: ModuleType, bv: str, pair: tuple[str, str]) -> None:
    """Same colliding triangle pairs and per-pair depth and normal as coal."""
    for i, (rot, pos) in enumerate(poses(len(pair[0]) + len(pair[1]), 4, 0.6)):
        rows = []
        for m in (REF, impl):
            req = m.CollisionRequest(m.CollisionRequestFlag.CONTACT, 1000)
            g1, g2 = bvh(m, bv, pair[0]), bvh(m, bv, pair[1])
            tf1, tf2 = transform(m, np.eye(3), np.zeros(3)), transform(m, rot, pos)
            rows.append(collision(m, g1, tf1, g2, tf2, req))
        (hit_ref, ref), (hit_got, got) = rows
        assert hit_got == hit_ref, f"pose {i}"
        compare_contacts(ref, got, f"pose {i}")


@pytest.mark.parametrize("pair", MESH_PAIRS, ids="-".join)
def test_mesh_mesh_distance(impl: ModuleType, pair: tuple[str, str]) -> None:
    """Distance and witness points between separated meshes (OBBRSS; OBB has no distance)."""
    for i, (rot, pos) in enumerate(poses(7 * len(pair[0]) + len(pair[1]), 3, 0.4)):
        offset = pos + np.array([1.0, 0.0, 0.0])
        rows = []
        for m in (REF, impl):
            g1, g2 = bvh(m, "BVHModelOBBRSS", pair[0]), bvh(m, "BVHModelOBBRSS", pair[1])
            tf1, tf2 = transform(m, np.eye(3), np.zeros(3)), transform(m, rot, offset)
            rows.append(signed_distance(m, g1, tf1, g2, tf2))
        (d_ref, ref), (d_got, got) = rows
        tol = gjk_tol(REF.DistanceRequest())
        close(d_ref, d_got, tol, f"pose {i} distance")
        if d_ref <= tol:
            # Overlapping surfaces: any intersection point is a witness.
            continue
        # Witness points are unique for random poses; triangle ids are not (shared edges).
        close(ref.getNearestPoint1(), got.getNearestPoint1(), point_tol(tol), f"pose {i} p1")
        close(ref.getNearestPoint2(), got.getNearestPoint2(), point_tol(tol), f"pose {i} p2")


@pytest.mark.parametrize("bv", BV_TYPES)
@pytest.mark.parametrize("mesh", MESHES)
@pytest.mark.parametrize("shape", ["Sphere", "Box", "Capsule", "Halfspace"])
def test_mesh_shape(impl: ModuleType, bv: str, mesh: str, shape: str) -> None:
    """Mesh against a primitive: collision always, distance with OBBRSS."""
    for i, (rot, pos) in enumerate(poses(len(mesh) * 5 + len(shape), 3, 0.7)):
        rows = []
        for m in (REF, impl):
            g1, g2 = bvh(m, bv, mesh), SHAPES[shape](m)
            tf1, tf2 = transform(m, np.eye(3), np.zeros(3)), transform(m, rot, pos)
            req = m.CollisionRequest(m.CollisionRequestFlag.CONTACT, 1000)
            hit, cres = collision(m, g1, tf1, g2, tf2, req)
            dist = signed_distance(m, g1, tf1, g2, tf2) if bv == "BVHModelOBBRSS" else None
            rows.append((hit, cres, dist))
        (hit_ref, c_ref, dist_ref), (hit_got, c_got, dist_got) = rows
        tol = gjk_tol(REF.CollisionRequest())
        what = f"{mesh}-{shape} pose {i}"
        assert hit_got == hit_ref, what
        compare_contacts(c_ref, c_got, what)
        if dist_ref is None or dist_got is None:
            continue
        (d_ref, ref), (d_got, got) = dist_ref, dist_got
        close(d_ref, d_got, tol, f"{what} distance")
        if d_ref > tol:
            close(ref.getNearestPoint1(), got.getNearestPoint1(), point_tol(tol), f"{what} p1")
            close(ref.getNearestPoint2(), got.getNearestPoint2(), point_tol(tol), f"{what} p2")
