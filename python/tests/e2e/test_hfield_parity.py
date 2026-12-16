"""Height fields match coal: construction, updates, collision in both orders and poses."""

from types import ModuleType

import numpy as np
import pytest
from _parity import REF, SHAPES, Obj, close, gjk_tol, point_tol, random_rotation, transform

HF_TYPES = ["HeightFieldOBBRSS", "HeightFieldAABB"]
# Above the minimal height: a cell side at the minimal height has no area, and the
# reference projects onto such triangles with uninitialized weights.
HEIGHTS = np.random.default_rng(11).uniform(0.02, 0.25, (6, 4))
TOL = gjk_tol(REF.CollisionRequest())


def height_field(
    m: ModuleType, kind: str, heights: np.ndarray = HEIGHTS, min_height: float = 0.0
) -> Obj:
    """Height field 0.9 m x 1.1 m over the given grid."""
    return getattr(m, kind)(0.9, 1.1, heights, min_height)


def contacts(res: Obj, cell_of: str) -> dict[int, Obj]:
    """Contacts keyed by height field cell: one per cell, in traversal order otherwise."""
    return {getattr(c, cell_of): c for c in res.getContacts()}


def compare_contacts(ref: Obj, got: Obj, cell_of: str, what: str) -> None:
    """Assert the same cells in contact, with the same depth, normal and witness points."""
    by_ref, by_got = contacts(ref, cell_of), contacts(got, cell_of)
    assert by_got.keys() == by_ref.keys(), what
    for cell, c_ref in by_ref.items():
        c_got = by_got[cell]
        where = f"{what} cell {cell}"
        close(c_ref.penetration_depth, c_got.penetration_depth, TOL, where)
        close(c_ref.normal, c_got.normal, point_tol(TOL), f"{where} normal")
        close(c_ref.pos, c_got.pos, point_tol(TOL), f"{where} pos")
        for name in ["getNearestPoint1", "getNearestPoint2"]:
            close(getattr(c_ref, name)(), getattr(c_got, name)(), point_tol(TOL), f"{where} {name}")


def collide_rows(m: ModuleType, args: tuple[Obj, ...], *, functor: bool) -> tuple[int, Obj]:
    """Return the number of contacts and the result of collide or ComputeCollision."""
    g1, t1, g2, t2 = args
    req = m.CollisionRequest(m.CollisionRequestFlag.CONTACT, 50)
    res = m.CollisionResult()
    n = (
        m.ComputeCollision(g1, g2)(t1, t2, req, res)
        if functor
        else m.collide(g1, t1, g2, t2, req, res)
    )
    return n, res


@pytest.mark.parametrize("kind", HF_TYPES)
@pytest.mark.parametrize(
    "shape", ["Sphere", "Capsule", "Cylinder", "Cone", "Ellipsoid", "Box", "Convex"]
)
@pytest.mark.parametrize("shape_first", [False, True], ids=["hfield-shape", "shape-hfield"])
@pytest.mark.parametrize("functor", [False, True], ids=["collide", "ComputeCollision"])
def test_collide_posed(
    impl: ModuleType, kind: str, shape: str, *, shape_first: bool, functor: bool
) -> None:
    """A height field in a random pose against shapes near its surface, in either order."""
    rng = np.random.default_rng(len(shape) + 7 * shape_first)
    hf_rot, hf_pos = random_rotation(rng), rng.uniform(-0.2, 0.2, 3)
    for z in [0.6, 0.35, 0.2, 0.05]:
        rot = random_rotation(rng)
        local = np.array([*rng.uniform(-0.35, 0.35, 2), z])
        pos = hf_rot @ local + hf_pos
        rows = []
        for m in (REF, impl):
            hf = (height_field(m, kind), transform(m, hf_rot, hf_pos))
            sh = (SHAPES[shape](m), transform(m, rot, pos))
            args = (*sh, *hf) if shape_first else (*hf, *sh)
            rows.append(collide_rows(m, args, functor=functor))
        (n_ref, ref), (n_got, got) = rows
        assert n_got == n_ref, f"z {z}"
        compare_contacts(ref, got, "b2" if shape_first else "b1", f"z {z}")


@pytest.mark.parametrize("kind", HF_TYPES)
def test_update_heights(impl: ModuleType, kind: str) -> None:
    """New heights refit the hierarchy and change the contacts like coal's."""
    rng = np.random.default_rng(3)
    new = rng.uniform(0.05, 0.4, HEIGHTS.shape)
    rows = []
    for m in (REF, impl):
        hf = height_field(m, kind, min_height=0.02)
        hf.updateHeights(new)
        hf.computeLocalAABB()
        row = [hf.getHeights(), hf.getMaxHeight(), hf.aabb_local.min_, hf.aabb_local.max_]
        tf = transform(m, np.eye(3), np.array([0.1, -0.2, 0.45]))
        rows.append(
            (row, collide_rows(m, (hf, m.Transform3s(), SHAPES["Sphere"](m), tf), functor=False))
        )
    (ref_row, (n_ref, ref)), (got_row, (n_got, got)) = rows
    for name, r, g in zip(
        ["heights", "max", "aabb min", "aabb max"], ref_row, got_row, strict=True
    ):
        close(r, g, 0.0, name)
    assert n_got == n_ref
    compare_contacts(ref, got, "b1", "updated")
    with pytest.raises(ValueError, match="does not have the same matrix size"):
        height_field(impl, kind).updateHeights(np.zeros((2, 2)))


@pytest.mark.parametrize("kind", HF_TYPES)
def test_heights_below_min_height(impl: ModuleType, kind: str) -> None:
    """Heights are raised to the minimal height; the maximal height stays the raw maximum."""
    ref, got = height_field(REF, kind, min_height=0.5), height_field(impl, kind, min_height=0.5)
    for name in ["getHeights", "getMinHeight", "getMaxHeight", "getXGrid", "getYGrid"]:
        close(getattr(ref, name)(), getattr(got, name)(), 0.0, name)


@pytest.mark.parametrize("kind", HF_TYPES)
def test_objects_and_copies(impl: ModuleType, kind: str) -> None:
    """CollisionObject boxes, copies and empty height fields as in coal."""
    rows = []
    for m in (REF, impl):
        hf = height_field(m, kind)
        tf = transform(m, random_rotation(np.random.default_rng(1)), np.array([0.3, 0.1, -0.2]))
        obj = m.CollisionObject(hf, tf)
        aabb = obj.getAABB()
        copy, clone, empty = getattr(m, kind)(hf), hf.clone(), getattr(m, kind)()
        rows.append(
            [
                aabb.min_,
                aabb.max_,
                hf.aabb_center,
                hf.aabb_radius,
                copy == hf,
                clone == hf,
                copy.aabb_radius,
                empty.getMinHeight(),
                empty.getMaxHeight(),
                len(empty.getXGrid()),
                hf.computeVolume(),
                hf.computeCOM(),
                hf.computeMomentofInertia(),
            ]
        )
    for i, (r, g) in enumerate(zip(*rows, strict=True)):
        close(r, g, 0.0, f"item {i}")


@pytest.mark.parametrize("kind", HF_TYPES)
@pytest.mark.parametrize(
    ("other", "error"),
    [
        ("Halfspace", RuntimeError),
        ("Plane", RuntimeError),
        ("TriangleP", ValueError),
        ("HeightField", ValueError),
    ],
)
def test_unsupported(impl: ModuleType, kind: str, other: str, error: type[Exception]) -> None:
    """Pairs coal rejects raise the same exception type in both orders."""
    for m in (REF, impl):
        hf = height_field(m, kind)
        g = height_field(m, kind) if other == "HeightField" else SHAPES[other](m)
        tf = m.Transform3s()
        for a, b in [(hf, g), (g, hf)]:
            with pytest.raises(error):
                m.collide(a, tf, b, tf, m.CollisionRequest(), m.CollisionResult())


@pytest.mark.parametrize("kind", HF_TYPES)
def test_no_distance(impl: ModuleType, kind: str) -> None:
    """Distance to a height field is not implemented, in either order."""
    for m in (REF, impl):
        hf, sphere, tf = height_field(m, kind), SHAPES["Sphere"](m), m.Transform3s()
        for a, b in [(hf, sphere), (sphere, hf)]:
            with pytest.raises(ValueError, match="height field and a shape is not implemented"):
                m.distance(a, tf, b, tf, m.DistanceRequest(), m.DistanceResult())


@pytest.mark.parametrize("kind", HF_TYPES)
def test_bounding_volume_guess(impl: ModuleType, kind: str) -> None:
    """The bounding-volume GJK guess needs the shape's local box, and then matches coal."""
    rows = []
    for m in (REF, impl):
        req = m.CollisionRequest(m.CollisionRequestFlag.CONTACT, 50)
        req.gjk_initial_guess = m.GJKInitialGuess.BoundingVolumeGuess
        hf, box = height_field(m, kind), SHAPES["Box"](m)
        tf = transform(m, np.eye(3), np.array([0.05, 0.1, 0.3]))
        with pytest.raises(RuntimeError):
            m.collide(hf, m.Transform3s(), box, tf, req, m.CollisionResult())
        box.computeLocalAABB()
        res = m.CollisionResult()
        rows.append((m.collide(hf, m.Transform3s(), box, tf, req, res), res))
    (n_ref, ref), (n_got, got) = rows
    assert n_got == n_ref
    compare_contacts(ref, got, "b1", "bounding volume guess")


@pytest.mark.parametrize("kind", HF_TYPES)
@pytest.mark.parametrize("shape", ["Sphere", "Box", "Convex"])
def test_margin_and_swept_sphere(impl: ModuleType, kind: str, shape: str) -> None:
    """A security margin and an inflated shape move the contacts or raise like coal."""
    rows = []
    for m in (REF, impl):
        sh = SHAPES[shape](m)
        sh.setSweptSphereRadius(0.03)
        req = m.CollisionRequest(m.CollisionRequestFlag.CONTACT, 50)
        req.security_margin = 0.02
        res = m.CollisionResult()
        tf = transform(m, random_rotation(np.random.default_rng(5)), np.array([0.1, 0.05, 0.55]))
        try:
            rows.append((m.collide(height_field(m, kind), m.Transform3s(), sh, tf, req, res), res))
        except RuntimeError as e:
            rows.append((type(e), None))
    (n_ref, ref), (n_got, got) = rows
    assert n_got == n_ref
    if ref is not None:
        compare_contacts(ref, got, "b1", "margin")
