"""M3: CollisionObject queries, functors and the dynamic AABB tree broadphase match coal."""

from collections.abc import Callable
from types import ModuleType

import numpy as np
import pytest
from _parity import (
    ANALYTIC_TOL_M,
    REF,
    SHAPES,
    Obj,
    close,
    gjk_tol,
    pair_tol,
    point_tol,
    random_rotation,
    scene,
    transform,
)

OBJECT_PAIRS = [("Sphere", "Box"), ("Ellipsoid", "Convex"), ("Capsule", "Halfspace")]


def query_objects(
    m: ModuleType, g: tuple[str, str], s: float
) -> tuple[Obj, Obj, Obj, Obj, Obj, Obj]:
    """Geometries, transforms and objects of a scene at offset s."""
    sc = scene(*g)
    g1, g2 = (SHAPES[n](m) for n in g)
    tf1, tf2 = sc.tfs(m, s)
    return g1, tf1, g2, tf2, m.CollisionObject(g1, tf1), m.CollisionObject(g2, tf2)


@pytest.mark.parametrize("g", OBJECT_PAIRS, ids="-".join)
@pytest.mark.parametrize("case", ["separated", "shallow", "deep"])
@pytest.mark.parametrize("api", ["objects", "ComputeCollision"])
def test_collide_api(impl: ModuleType, g: tuple[str, str], case: str, api: str) -> None:
    """collide() on CollisionObjects and the ComputeCollision functor agree with coal."""
    s = scene(*g).offsets()[case]
    rows = []
    for m in (REF, impl):
        g1, tf1, g2, tf2, o1, o2 = query_objects(m, g, s)
        req, res = m.CollisionRequest(), m.CollisionResult()
        if api == "objects":
            hit = m.collide(o1, o2, req, res)
        else:
            hit = m.ComputeCollision(g1, g2)(tf1, tf2, req, res)
        rows.append((bool(hit), res))
    (hit_ref, ref), (hit_got, got) = rows
    tol = pair_tol(*g, REF.CollisionRequest())
    assert hit_got == hit_ref
    assert got.numContacts() == ref.numContacts()
    if hit_ref:
        c_ref, c_got = ref.getContact(0), got.getContact(0)
        close(c_ref.penetration_depth, c_got.penetration_depth, tol, "depth")
        close(c_ref.normal, c_got.normal, point_tol(tol), "normal")


@pytest.mark.parametrize("g", OBJECT_PAIRS, ids="-".join)
@pytest.mark.parametrize("case", ["separated", "shallow"])
@pytest.mark.parametrize("api", ["objects", "ComputeDistance"])
def test_distance_api(impl: ModuleType, g: tuple[str, str], case: str, api: str) -> None:
    """distance() on CollisionObjects and the ComputeDistance functor agree with coal."""
    s = scene(*g).offsets()[case]
    rows = []
    for m in (REF, impl):
        g1, tf1, g2, tf2, o1, o2 = query_objects(m, g, s)
        req, res = m.DistanceRequest(), m.DistanceResult()
        if api == "objects":
            d = m.distance(o1, o2, req, res)
        else:
            d = m.ComputeDistance(g1, g2)(tf1, tf2, req, res)
        rows.append((d, res))
    (d_ref, ref), (d_got, got) = rows
    tol = pair_tol(*g, REF.DistanceRequest())
    ptol = point_tol(tol)
    close(d_ref, d_got, tol, "distance")
    close(ref.normal, got.normal, ptol, "normal")
    close(ref.getNearestPoint1(), got.getNearestPoint1(), ptol, "p1")
    close(ref.getNearestPoint2(), got.getNearestPoint2(), ptol, "p2")


def test_object_transform_and_aabb(impl: ModuleType) -> None:
    """Moving an object updates its transform and, after computeAABB, its AABB."""
    rng = np.random.default_rng(11)
    rot, pos = random_rotation(rng), rng.uniform(-1, 1, 3)
    rows = []
    for m in (REF, impl):
        obj = m.CollisionObject(SHAPES["Box"](m))
        obj.setTransform(transform(m, rot, pos))
        obj.computeAABB()
        moved = obj.getAABB()
        obj.setTranslation(-pos)
        obj.computeAABB()
        rows.append([
            obj.getTranslation(),
            obj.getRotation(),
            obj.isIdentityTransform(),
            obj.getObjectType(),
            obj.getNodeType(),
            moved.min_,
            moved.max_,
            obj.getAABB().min_,
            obj.getAABB().max_,
        ])  # fmt: skip
    for i, (ref, got) in enumerate(zip(*rows, strict=True)):
        close(ref, got, ANALYTIC_TOL_M, f"value {i}")


def scattered(m: ModuleType, seed: int) -> list[Obj]:
    """Ten primitives at seeded random poses in a 2 m cube, some overlapping."""
    rng = np.random.default_rng(seed)
    names = ["Sphere", "Box", "Capsule", "Cylinder", "Ellipsoid"] * 2
    return [
        m.CollisionObject(SHAPES[n](m), transform(m, random_rotation(rng), rng.uniform(-1, 1, 3)))
        for n in names
    ]


def colliding_pairs(m: ModuleType, objects: list[Obj]) -> list[bool]:
    """For every object pair, whether the broadphase reports it colliding."""
    manager = m.DynamicAABBTreeCollisionManager()
    for obj in objects:
        manager.registerObject(obj)
    manager.setup()
    callback = m.CollisionCallBackCollect(100)
    manager.collide(callback)
    n = len(objects)
    return [found(callback, objects[i], objects[j]) for i in range(n) for j in range(i + 1, n)]


def found(callback: Obj, a: Obj, b: Obj) -> bool:
    """Whether a callback collected the pair in either order (the order is traversal's)."""
    return callback.exist(a, b) or callback.exist(b, a)


@pytest.mark.parametrize("seed", range(3))
def test_broadphase_self_collision(impl: ModuleType, seed: int) -> None:
    """Dynamic AABB tree finds the same colliding pairs as coal."""
    ref = colliding_pairs(REF, scattered(REF, seed))
    got = colliding_pairs(impl, scattered(impl, seed))
    assert any(ref), "scene must contain collisions"
    assert got == ref


@pytest.mark.parametrize("seed", range(3))
def test_broadphase_query_and_update(impl: ModuleType, seed: int) -> None:
    """A query object against the manager, before and after moving objects and update()."""
    rows = []
    for m in (REF, impl):
        objects = scattered(m, seed)
        query = m.CollisionObject(m.Box(0.8, 0.8, 0.8), m.Transform3s())
        manager = m.DynamicAABBTreeCollisionManager()
        for obj in objects:
            manager.registerObject(obj)
        manager.setup()
        before = m.CollisionCallBackCollect(100)
        manager.collide(query, before)
        for obj in objects[::2]:
            obj.setTranslation(obj.getTranslation() * 3)
            obj.computeAABB()
        manager.update()
        after = m.CollisionCallBackCollect(100)
        manager.collide(query, after)
        rows.append([
            manager.size(),
            [found(before, query, o) for o in objects],
            [found(after, query, o) for o in objects],
        ])  # fmt: skip
    assert any(rows[0][1]), "query must hit something"
    assert rows[0][1] != rows[0][2], "update must change the result"
    assert rows[1] == rows[0]


@pytest.mark.parametrize("seed", range(3))
def test_broadphase_distance(impl: ModuleType, seed: int) -> None:
    """Smallest distance between any two objects of the manager."""
    distances = []
    for m in (REF, impl):
        objects = scattered(m, seed)
        for k, obj in enumerate(objects):
            # Spread out so the minimum is a positive distance, not a penetration.
            obj.setTranslation(obj.getTranslation() * 3 + np.array([0.0, 0.0, 2.0 * k]))
            obj.computeAABB()
        manager = m.DynamicAABBTreeCollisionManager()
        for obj in objects:
            manager.registerObject(obj)
        manager.setup()
        callback = m.DistanceCallBackDefault()
        manager.distance(callback)
        distances.append(callback.data.result.min_distance)
    assert distances[0] > 0
    close(distances[0], distances[1], gjk_tol(REF.DistanceRequest()), "min distance")


def owner(o: Obj, geometries: list[Obj]) -> int:
    """Index of the geometry o is, found by changing o and seeing which one changes."""
    if hasattr(o, "setSweptSphereRadius"):
        o.setSweptSphereRadius(0.25)
        radii = [
            g.getSweptSphereRadius() if hasattr(g, "getSweptSphereRadius") else 0
            for g in geometries
        ]
        o.setSweptSphereRadius(0.0)
        return radii.index(0.25)
    return next(i for i, g in enumerate(geometries) if type(g) is type(o))


def contact_owner_rows(m: ModuleType) -> dict[str, list[int]]:
    """Which input geometries Contact.o1 and Contact.o2 are for each way of colliding."""
    from test_m2_meshes import bvh  # noqa: PLC0415 -- shared test mesh

    box, sphere, mesh = m.Box(1.0, 1.0, 1.0), m.Sphere(0.5), bvh(m, "BVHModelOBBRSS", "box")
    geometries = [box, sphere, mesh]
    tf1, tf2 = m.Transform3s(), transform(m, np.eye(3), np.array([0.6, 0.0, 0.0]))
    rows = {}

    def record(name: str, query: Callable[[Obj], object]) -> Obj:
        res = m.CollisionResult()
        query(res)
        c = res.getContact(0)
        rows[name] = [owner(c.o1, geometries), owner(c.o2, geometries)]
        return c

    c = record("geometries", lambda r: m.collide(box, tf1, sphere, tf2, m.CollisionRequest(), r))
    record("swapped", lambda r: m.collide(sphere, tf2, box, tf1, m.CollisionRequest(), r))
    o1, o2 = m.CollisionObject(box, tf1), m.CollisionObject(mesh, tf2)
    record("objects", lambda r: m.collide(o1, o2, m.CollisionRequest(), r))
    record("shape mesh", lambda r: m.collide(sphere, tf1, mesh, tf2, m.CollisionRequest(), r))
    record("mesh shape", lambda r: m.collide(mesh, tf1, sphere, tf2, m.CollisionRequest(), r))
    record("functor", lambda r: m.ComputeCollision(sphere, box)(tf1, tf2, m.CollisionRequest(), r))
    record("added", lambda r: r.addContact(c))
    manager = m.DynamicAABBTreeCollisionManager()
    for obj in (m.CollisionObject(sphere, tf1), m.CollisionObject(box, tf2)):
        manager.registerObject(obj)
    manager.setup()
    callback = m.CollisionCallBackDefault()
    manager.collide(callback)
    record("broadphase", lambda r: r.addContact(callback.data.result.getContact(0)))
    rows["broadphase"].sort()
    rows["default"] = [int(m.Contact().o1 is None), int(m.Contact().o2 is None)]
    return rows


def test_contact_objects(impl: ModuleType) -> None:
    """Contact.o1 and Contact.o2 are the queried geometries, not copies, in reference order."""
    assert contact_owner_rows(impl) == contact_owner_rows(REF)


def built_contacts(m: ModuleType) -> list[tuple[list[Obj], Obj]]:
    """Contacts from every geometry constructor, with the geometries they were given."""
    box, sphere = m.Box(1.0, 1.0, 1.0), m.Sphere(0.5)
    pos, normal = np.array([0.1, -0.2, 0.3]), np.array([0.0, 0.6, 0.8])
    return [
        ([box, sphere], m.Contact(box, sphere, 3, 4)),
        ([box, sphere], m.Contact(sphere, box, -1, 7, pos, normal, 0.25)),
        ([box, sphere], m.Contact(None, box, 0, 1, pos, normal, -0.5)),
    ]


def contact_points(c: Obj) -> list[Obj]:
    """Position, normal and nearest points of a contact."""
    return [c.pos, c.normal, c.getNearestPoint1(), c.getNearestPoint2()]


def test_contact_from_geometries(impl: ModuleType) -> None:
    """Contact(o1, o2, b1, b2[, pos, normal, depth]) sets fields and geometries as the reference."""
    for (geometries, ref), (got_geometries, got) in zip(
        built_contacts(REF), built_contacts(impl), strict=True
    ):
        for field in ("b1", "b2", "penetration_depth"):
            assert getattr(got, field) == getattr(ref, field), field
        close(contact_points(ref), contact_points(got), 0.0, "pos, normal, nearest points")
        for o in ("o1", "o2"):
            r, g = getattr(ref, o), getattr(got, o)
            assert (g is None) == (r is None), o
            if r is not None:
                assert owner(g, got_geometries) == owner(r, geometries), o


def test_contact_equality_compares_geometries(impl: ModuleType) -> None:
    """Contacts on the same geometries and values are equal; other geometries differ."""
    pos, normal = np.array([0.1, -0.2, 0.3]), np.array([0.0, 0.6, 0.8])
    for m in (REF, impl):
        box, sphere = m.Box(1.0, 1.0, 1.0), m.Sphere(0.5)
        c = m.Contact(box, sphere, 1, 2, pos, normal, 0.25)
        assert c == m.Contact(box, sphere, 1, 2, pos, normal, 0.25)
        assert c != m.Contact(sphere, box, 1, 2, pos, normal, 0.25)
        assert c != m.Contact(None, sphere, 1, 2, pos, normal, 0.25)
        assert c != m.Contact(m.Box(1.0, 1.0, 1.0), sphere, 1, 2, pos, normal, 0.25)
        with pytest.raises(TypeError):
            m.Contact(box, sphere, 1)
        with pytest.raises(TypeError):
            m.Contact(m.CollisionObject(box), sphere, 1, 2)
