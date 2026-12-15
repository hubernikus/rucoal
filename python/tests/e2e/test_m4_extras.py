"""M4: contact patches, height fields and octrees match coal."""

from types import ModuleType

import numpy as np
import pytest
from _parity import (
    REF,
    SHAPES,
    Obj,
    close,
    collision,
    gjk_tol,
    pair_tol,
    point_tol,
    random_rotation,
    same_point_sets,
    scene,
    transform,
)


def rot_z(angle_rad: float) -> np.ndarray:
    """Rotation about the z axis."""
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


# Face contacts give polygon patches; the last two are curved and sampled.
PATCH_CASES = [
    ("Box", "Box", rot_z(0.3), np.array([0.1, 0.05, 0.79])),
    ("Box", "Halfspace", rot_z(0.3), np.array([0.0, 0.0, -0.39])),
    ("Convex", "Box", np.eye(3), np.array([0.05, 0.0, 0.79])),
    ("Box", "Convex", rot_z(0.5), np.array([0.05, 0.0, 0.73])),
    ("Cylinder", "Halfspace", np.eye(3), np.array([0.0, 0.0, -0.29])),
    ("Cylinder", "Box", rot_z(0.2), np.array([0.0, 0.0, 0.69])),
]


def patches(
    m: ModuleType, g: tuple[str, str], tf2: tuple[np.ndarray, np.ndarray], *, functor: bool
) -> list[tuple[float, np.ndarray, dict[str, list[np.ndarray]]]]:
    """Contact patches of module m as (depth, normal, point sets)."""
    g1, g2 = (SHAPES[n](m) for n in g)
    t1, t2 = m.Transform3s(), transform(m, *tf2)
    hit, cres = collision(m, g1, t1, g2, t2)
    assert hit, "patch case must collide"
    preq = m.ContactPatchRequest(3)
    pres = m.ContactPatchResult(preq)
    if functor:
        m.ComputeContactPatch(g1, g2)(t1, t2, cres, preq, pres)
    else:
        m.computeContactPatch(g1, t1, g2, t2, cres, preq, pres)
    out = []
    for i in range(pres.numContactPatches()):
        p = pres.getContactPatch(i)
        n = p.size()
        points = {
            name: [np.asarray(getattr(p, name)(k)) for k in range(n)]
            for name in ["getPoint", "getPointShape1", "getPointShape2"]
        }
        out.append((p.penetration_depth, np.asarray(p.getNormal()), points))
    return out


@pytest.mark.parametrize("case", range(len(PATCH_CASES)))
@pytest.mark.parametrize("functor", [False, True], ids=["function", "ComputeContactPatch"])
def test_contact_patch(impl: ModuleType, case: int, *, functor: bool) -> None:
    """Same patches as coal: depth, normal and polygon points (in any cyclic order)."""
    a, b, rot, pos = PATCH_CASES[case]
    ref = patches(REF, (a, b), (rot, pos), functor=functor)
    got = patches(impl, (a, b), (rot, pos), functor=functor)
    tol = pair_tol(a, b, REF.CollisionRequest())
    assert len(got) == len(ref)
    assert ref, "case must produce a patch"
    for i, (r, g) in enumerate(zip(ref, got, strict=True)):
        close(r[0], g[0], tol, f"patch {i} depth")
        close(r[1], g[1], point_tol(tol), f"patch {i} normal")
        # Points are clipped from the contact normal, so they inherit its tolerance.
        for name, points in r[2].items():
            same_point_sets(points, g[2][name], point_tol(tol), f"patch {i} {name}")


def test_contact_patch_request_defaults(impl: ModuleType) -> None:
    """ContactPatchRequest defaults and setters."""
    rows = []
    for m in (REF, impl):
        req = m.ContactPatchRequest()
        row = [req.max_num_patch, req.getNumSamplesCurvedShapes(), req.getPatchTolerance()]
        req.setNumSamplesCurvedShapes(20)
        req.setPatchTolerance(1e-2)
        rows.append([*row, req.getNumSamplesCurvedShapes(), req.getPatchTolerance()])
    close(rows[0], rows[1], 0.0, "request")


@pytest.mark.parametrize("g", [("Box", "Box"), ("Convex", "Cylinder"), ("Box", "Halfspace")])
def test_contact_patch_random_poses(impl: ModuleType, g: tuple[str, str]) -> None:
    """Shallow random contacts give single-point patches at coal's contact."""
    sc = scene(*g)
    s = sc.offsets()["shallow"]
    rows = []
    for m in (REF, impl):
        g1, g2 = (SHAPES[n](m) for n in g)
        t1, t2 = sc.tfs(m, s)
        _, cres = collision(m, g1, t1, g2, t2)
        preq = m.ContactPatchRequest()
        pres = m.ContactPatchResult(preq)
        m.computeContactPatch(g1, t1, g2, t2, cres, preq, pres)
        p = pres.getContactPatch(0)
        rows.append((p.size(), [np.asarray(p.getPoint(k)) for k in range(p.size())]))
    tol = point_tol(pair_tol(*g, REF.CollisionRequest()))
    assert rows[1][0] == rows[0][0], g
    same_point_sets(rows[0][1], rows[1][1], tol, f"{g}")


HEIGHTS = np.random.default_rng(5).uniform(0.0, 0.2, (5, 6))
HF_TYPES = ["HeightFieldOBBRSS", "HeightFieldAABB"]


def height_field(m: ModuleType, kind: str) -> Obj:
    """Height field 1 m x 1.2 m over a 5 x 6 grid of seeded heights."""
    return getattr(m, kind)(1.0, 1.2, HEIGHTS, -0.1)


@pytest.mark.parametrize("kind", HF_TYPES)
def test_height_field_fields(impl: ModuleType, kind: str) -> None:
    """Grid, heights and bounds as coal stores them."""
    ref, got = height_field(REF, kind), height_field(impl, kind)
    for name in ["getXGrid", "getYGrid", "getHeights", "getMinHeight", "getMaxHeight"]:
        close(getattr(ref, name)(), getattr(got, name)(), 0.0, name)
    for name in ["getXDim", "getYDim", "getNodeType", "getObjectType"]:
        close(getattr(ref, name)(), getattr(got, name)(), 0.0, name)
    ref.computeLocalAABB()
    got.computeLocalAABB()
    close(ref.aabb_local.min_, got.aabb_local.min_, 0.0, "aabb min")
    close(ref.aabb_local.max_, got.aabb_local.max_, 0.0, "aabb max")


@pytest.mark.parametrize("kind", HF_TYPES)
@pytest.mark.parametrize("shape", ["Sphere", "Box", "Capsule", "Convex"])
def test_height_field_collide(impl: ModuleType, kind: str, shape: str) -> None:
    """Shapes resting on, above and sunk into a height field (coal has no HF distance)."""
    rng = np.random.default_rng(len(shape))
    for z in [0.8, 0.45, 0.3, 0.1]:
        rot = random_rotation(rng)
        pos = np.array([*rng.uniform(-0.3, 0.3, 2), z])
        rows = []
        for m in (REF, impl):
            req = m.CollisionRequest(m.CollisionRequestFlag.CONTACT, 100)
            rows.append(
                collision(
                    m,
                    height_field(m, kind),
                    m.Transform3s(),
                    SHAPES[shape](m),
                    transform(m, rot, pos),
                    req,
                )
            )
        (hit_ref, ref), (hit_got, got) = rows
        tol = gjk_tol(REF.CollisionRequest())
        assert hit_got == hit_ref, f"z {z}"
        # Contacts per cell are unique; their order follows the traversal.
        by_cell = [{c.b1: c for c in res.getContacts()} for res in (ref, got)]
        assert by_cell[1].keys() == by_cell[0].keys(), f"z {z}"
        for cell, c_ref in by_cell[0].items():
            c_got = by_cell[1][cell]
            close(c_ref.penetration_depth, c_got.penetration_depth, tol, f"z {z} cell {cell}")
            close(c_ref.normal, c_got.normal, point_tol(tol), f"z {z} cell {cell} normal")


OCTREE_POINTS = np.random.default_rng(9).uniform(-0.5, 0.5, (60, 3))


def test_octree(impl: ModuleType) -> None:
    """Small octree: structure, and collision with a box inside and outside."""
    rows, depths = [], []
    for m in (REF, impl):
        tree = m.makeOctree(OCTREE_POINTS, 0.1)
        row: list[Obj] = [tree.size(), tree.getResolution(), tree.getTreeDepth()]
        row.append(len(tree.toBoxes()))
        depth: list[float] = []
        for pos in [np.zeros(3), np.array([0.0, 0.0, 0.9]), np.array([0.4, 0.4, 0.55])]:
            req = m.CollisionRequest(m.CollisionRequestFlag.CONTACT, 100)
            box_tf = transform(m, np.eye(3), pos)
            hit, res = collision(m, tree, m.Transform3s(), m.Box(0.3, 0.3, 0.3), box_tf, req)
            row += [hit, res.numContacts()]
            # Contacts share leaf ids and axis-aligned faces tie on the normal, so only the
            # multiset of depths is unique.
            depth += sorted(c.penetration_depth for c in res.getContacts())
        rows.append(row)
        depths.append(depth)
    assert rows[1] == rows[0]
    close(depths[0], depths[1], gjk_tol(REF.CollisionRequest()), "depths")
