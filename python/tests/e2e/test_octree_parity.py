"""Octrees match the reference against shapes, meshes, octrees, height fields and .bt files."""

from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
from _parity import (
    OCTAHEDRON,
    OCTAHEDRON_TRIS,
    REF,
    SHAPES,
    Obj,
    close,
    gjk_tol,
    point_tol,
    random_rotation,
    transform,
)

BT_FILE = Path(__file__).parents[3] / "crates" / "rucoal" / "tests" / "data" / "octree.bt"
POINTS = np.random.default_rng(21).uniform(-0.4, 0.4, (80, 3))
OTHER_POINTS = np.random.default_rng(22).uniform(-0.3, 0.3, (40, 3))
TOL = gjk_tol(REF.CollisionRequest())
HF_TYPES = ["HeightFieldAABB", "HeightFieldOBBRSS"]


def poses(seed: int, count: int = 8, spread: float = 0.9) -> list[tuple[np.ndarray, np.ndarray]]:
    """Random rotations and translations, some overlapping the octree and some not."""
    rng = np.random.default_rng(seed)
    return [(random_rotation(rng), rng.uniform(-spread, spread, 3)) for _ in range(count)]


def octree(m: ModuleType, points: np.ndarray = POINTS) -> Obj:
    """Octree of module m at 0.1 m resolution."""
    return m.makeOctree(points, 0.1)


def mesh(m: ModuleType) -> Obj:
    """Octahedron as an OBBRSS triangle mesh."""
    model = m.BVHModelOBBRSS()
    model.beginModel(len(OCTAHEDRON_TRIS), len(OCTAHEDRON))
    model.addVertices(OCTAHEDRON)
    model.addTriangles(OCTAHEDRON_TRIS)
    model.endModel()
    return model


def run(m: ModuleType, query: Callable[[ModuleType], list[Obj]]) -> list[Obj]:
    """Query results, or the error message where the module raises."""
    try:
        return query(m)
    except Exception as error:  # noqa: BLE001 -- both modules must raise alike
        # The reference prefixes the message with its source location.
        return [str(error).strip().rsplit("message: ", 1)[-1]]


def collide_row(  # noqa: PLR0913, PLR0917 -- mirrors the collide arguments
    m: ModuleType, g1: Obj, tf1: Obj, g2: Obj, tf2: Obj, req: Obj
) -> list[Obj]:
    """Contact count, contact depths, and mesh and height field cells in contact."""
    res = m.CollisionResult()
    n = m.collide(g1, tf1, g2, tf2, req, res)
    contacts = res.getContacts()
    # Octree node ids are addresses in the reference, so only the other geometry's
    # primitives compare. Contacts with shapes and meshes record the octree first.
    both = isinstance(g1, m.OcTree) and isinstance(g2, m.OcTree)
    hf_first = g1.getObjectType() == m.OBJECT_TYPE.OT_HFIELD
    cells = [] if both else sorted(c.b1 if hf_first else c.b2 for c in contacts)
    return [n, sorted(c.penetration_depth for c in contacts), cells]


def contact_request(m: ModuleType) -> Obj:
    """Request for up to 100 contacts."""
    return m.CollisionRequest(m.CollisionRequestFlag.CONTACT, 100)


def leaf_request(m: ModuleType) -> Obj:
    """Request without contacts, so octree pairs descend to their leaves."""
    req = m.CollisionRequest()
    req.enable_contact = False
    return req


def compare_collisions(
    impl: ModuleType,
    make: Callable[[ModuleType], tuple[Obj, Obj]],
    seed: int,
    request: Callable[[ModuleType], Obj] = contact_request,
) -> None:
    """Collide the pair at each pose in both modules and both orders."""
    req_of = {m: request(m) for m in (REF, impl)}
    for k, (rot, pos) in enumerate(poses(seed)):
        rows = []
        for m in (REF, impl):
            g1, g2 = make(m)
            tf1, tf2 = m.Transform3s(), transform(m, rot, pos)
            req = req_of[m]
            rows.append(
                (
                    run(
                        m,
                        lambda m, g1=g1, g2=g2, a=tf1, b=tf2, r=req: collide_row(
                            m, g1, a, g2, b, r
                        ),
                    ),
                    run(
                        m,
                        lambda m, g1=g1, g2=g2, a=tf1, b=tf2, r=req: collide_row(
                            m, g2, b, g1, a, r
                        ),
                    ),
                )
            )
        for order in range(2):
            ref, got = rows[0][order], rows[1][order]
            what = f"pose {k} order {order}"
            if isinstance(ref[0], str) or isinstance(got[0], str):
                assert got == ref, what
                continue
            assert (got[0], got[2]) == (ref[0], ref[2]), what
            close(ref[1], got[1], TOL, what)


def compare_distances(
    impl: ModuleType, make: Callable[[ModuleType], tuple[Obj, Obj]], seed: int
) -> None:
    """Distances, nearest points and normals of the pair in both modules and both orders."""
    for k, (rot, pos) in enumerate(poses(seed, spread=1.5)):
        rows = []
        for m in (REF, impl):
            g1, g2 = make(m)
            tfs = (m.Transform3s(), transform(m, rot, pos))

            def query(m: ModuleType, g1: Obj = g1, g2: Obj = g2, tfs: tuple = tfs) -> list[Obj]:
                out = []
                for a, ta, b, tb in [(g1, tfs[0], g2, tfs[1]), (g2, tfs[1], g1, tfs[0])]:
                    res = m.DistanceResult()
                    d = m.distance(a, ta, b, tb, m.DistanceRequest(), res)
                    out.append((d, res.getNearestPoint1(), res.getNearestPoint2(), res.normal))
                return out

            rows.append(run(m, query))
        ref, got = rows
        what = f"pose {k}"
        if isinstance(ref[0], str) or isinstance(got[0], str):
            assert got == ref, what
            continue
        for (d_ref, *p_ref), (d_got, *p_got) in zip(ref, got, strict=True):
            close(d_ref, d_got, TOL, what)
            if d_ref > 0:
                close(p_ref, p_got, point_tol(TOL), f"{what} points")


@pytest.mark.parametrize("shape", SHAPES)
def test_octree_shape_collision(impl: ModuleType, shape: str) -> None:
    """Octree against each shape."""
    compare_collisions(impl, lambda m: (octree(m), SHAPES[shape](m)), 1)


@pytest.mark.parametrize("shape", SHAPES)
def test_octree_shape_distance(impl: ModuleType, shape: str) -> None:
    """Distance from an octree to each shape."""
    compare_distances(impl, lambda m: (octree(m), SHAPES[shape](m)), 2)


def test_octree_mesh(impl: ModuleType) -> None:
    """Octree against a triangle mesh."""
    compare_collisions(impl, lambda m: (octree(m), mesh(m)), 3)
    compare_distances(impl, lambda m: (octree(m), mesh(m)), 4)


def test_octree_octree(impl: ModuleType) -> None:
    """Octree against octree, the root-box contact included."""
    compare_collisions(impl, lambda m: (octree(m), octree(m, OTHER_POINTS)), 5)
    compare_collisions(impl, lambda m: (octree(m), octree(m, OTHER_POINTS)), 5, leaf_request)
    compare_distances(impl, lambda m: (octree(m), octree(m, OTHER_POINTS)), 6)
    rows = []
    for m in (REF, impl):
        far = transform(m, np.eye(3), np.array([5.0, 0.0, 0.0]))
        res = m.CollisionResult()
        n = m.collide(octree(m), m.Transform3s(), octree(m), far, m.CollisionRequest(), res)
        rows.append([n, [(c.b1, c.b2) for c in res.getContacts()]])
    assert rows[1] == rows[0]


@pytest.mark.parametrize("kind", HF_TYPES)
def test_octree_height_field(impl: ModuleType, kind: str) -> None:
    """Octree against a height field; their distance is not implemented."""
    heights = np.random.default_rng(23).uniform(0.02, 0.25, (6, 4))

    def make(m: ModuleType) -> tuple[Obj, Obj]:
        return octree(m), getattr(m, kind)(0.9, 1.1, heights, 0.0)

    compare_collisions(impl, make, 7)
    compare_distances(impl, make, 8)


def test_contact_patch_is_not_implemented(impl: ModuleType) -> None:
    """Contact patches with an octree raise once the pair collides."""
    rows = []
    for m in (REF, impl):
        tree, box = octree(m), m.Box(0.3, 0.3, 0.3)
        res = m.CollisionResult()
        m.collide(tree, m.Transform3s(), box, m.Transform3s(), m.CollisionRequest(), res)
        preq = m.ContactPatchRequest()
        rows.append(
            run(
                m,
                lambda m, t=tree, b=box, r=res, q=preq: [
                    m.computeContactPatch(
                        t, m.Transform3s(), b, m.Transform3s(), r, q, m.ContactPatchResult(q)
                    )
                ],
            )
        )
    assert rows[1] == rows[0]


def test_bt_file(impl: ModuleType) -> None:
    """A .bt file written by octomap loads into the same boxes and collides alike."""
    rows = []
    for m in (REF, impl):
        tree = m.MeshLoader().loadOctree(str(BT_FILE))
        tree.computeLocalAABB()
        box = transform(m, np.eye(3), np.array([0.1, 0.0, 0.0]))
        hit = collide_row(m, tree, m.Transform3s(), m.Sphere(0.2), box, m.CollisionRequest())
        rows.append(
            [
                tree.size(),
                tree.getResolution(),
                [list(b) for b in tree.toBoxes()],
                np.asarray(tree.aabb_local.min_).tolist(),
                np.asarray(tree.aabb_local.max_).tolist(),
                hit,
            ]
        )
    assert rows[1] == rows[0]
