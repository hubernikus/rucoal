"""Broadphase default callbacks, half-spaces and planes, and manager-to-manager queries."""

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
    random_rotation,
    same_point_sets,
    transform,
)


def scattered(m: ModuleType, seed: int, unbounded: str | None = None) -> list[Obj]:
    """Ten seeded primitives in a 2 m cube, plus a tilted unbounded shape 1 m off the origin."""
    rng = np.random.default_rng(seed)
    names = ["Sphere", "Box", "Capsule", "Cylinder", "Ellipsoid"] * 2
    objects = [
        m.CollisionObject(SHAPES[n](m), transform(m, random_rotation(rng), rng.uniform(-1, 1, 3)))
        for n in names
    ]
    if unbounded is not None:
        rotation = random_rotation(rng)
        tf = transform(m, rotation, rotation @ np.array([0.0, 0.0, -1.0]))
        objects.append(m.CollisionObject(SHAPES[unbounded](m), tf))
    return objects


def manager(m: ModuleType, objects: list[Obj]) -> Obj:
    """Return a dynamic AABB tree holding the objects."""
    mgr = m.DynamicAABBTreeCollisionManager()
    for obj in objects:
        mgr.registerObject(obj)
    mgr.setup()
    return mgr


def pair_mask(callback: Obj, a: list[Obj], b: list[Obj]) -> list[bool]:
    """For every pair of a and b, whether the callback collected it in either order."""
    return [callback.exist(x, y) or callback.exist(y, x) for x in a for y in b if x is not y]


@pytest.mark.parametrize("unbounded", ["Halfspace", "Plane"])
@pytest.mark.parametrize("seed", range(3))
def test_unbounded_candidates(impl: ModuleType, seed: int, unbounded: str) -> None:
    """Half-spaces and planes are culled by their exact overlap, not their boxes."""
    rows = []
    for m in (REF, impl):
        objects = scattered(m, seed, unbounded)
        callback = m.CollisionCallBackCollect(100)
        manager(m, objects).collide(callback)
        rows.append(pair_mask(callback, objects[-1:], objects[:-1]))
    assert any(rows[0]), "the unbounded shape must overlap some objects"
    assert not all(rows[0]), "the unbounded shape must cull some objects"
    assert rows[1] == rows[0]


@pytest.mark.parametrize("num_max_contacts", [1, 100])
@pytest.mark.parametrize("seed", range(3))
def test_collision_callback_default(impl: ModuleType, seed: int, num_max_contacts: int) -> None:
    """The default callback stops at num_max_contacts and accumulates the contacts."""
    rows = []
    for m in (REF, impl):
        objects = scattered(m, seed, "Halfspace")
        callback = m.CollisionCallBackDefault()
        callback.data.request.num_max_contacts = num_max_contacts
        manager(m, objects).collide(callback)
        result = callback.data.result
        rows.append([callback.data.done, result.isCollision(), result.numContacts()])
    assert rows[0][1], "scene must contain collisions"
    assert rows[1] == rows[0]


@pytest.mark.parametrize("seed", range(3))
def test_manager_against_manager(impl: ModuleType, seed: int) -> None:
    """Collision and distance between the objects of two managers, and of one object."""
    rows = []
    for m in (REF, impl):
        objects = scattered(m, seed)
        left, right = manager(m, objects[:5]), manager(m, objects[5:])
        collect = m.CollisionCallBackCollect(100)
        left.collide(right, collect)
        mask = pair_mask(collect, objects[:5], objects[5:])
        dist = m.DistanceCallBackDefault()
        far = m.CollisionObject(m.Sphere(0.1), transform(m, np.eye(3), np.array([5.0, 0, 0])))
        left.distance(far, dist)
        rows.append([mask, dist.data.result.min_distance, left.size(), right.empty()])
    assert rows[1][0] == rows[0][0]
    assert rows[1][2:] == rows[0][2:]
    close(rows[0][1], rows[1][1], gjk_tol(REF.DistanceRequest()), "min distance")


@pytest.mark.parametrize("seed", range(3))
def test_boxes_read_at_query_time(impl: ModuleType, seed: int) -> None:
    """Leaf tests use the objects' current boxes and shapes even when the tree is stale."""
    rows = []
    for m in (REF, impl):
        objects = scattered(m, seed)
        mgr = manager(m, objects)
        rng = np.random.default_rng(seed)
        for obj in objects[::2]:
            obj.setTranslation(rng.uniform(-1, 1, 3))
            obj.computeAABB()
        halfspace = SHAPES["Halfspace"](m)
        objects[1].setCollisionGeometry(halfspace, True)  # noqa: FBT003 -- coal's positional API
        collect, one = m.CollisionCallBackCollect(100), m.CollisionCallBackCollect(100)
        mgr.collide(collect)
        mgr.collide(objects[0], one)
        rows.append([pair_mask(collect, objects, objects), pair_mask(one, objects[:1], objects)])
    assert any(rows[0][0]), "scene must contain candidate pairs"
    assert rows[1] == rows[0]


@pytest.mark.parametrize("seed", range(3))
def test_update_after_moves(impl: ModuleType, seed: int) -> None:
    """update() after every object moved: the same contacts.

    Their order follows the tree's shape, which in the reference depends on node addresses.
    """
    rows = []
    for m in (REF, impl):
        rng = np.random.default_rng(seed)
        objects = [
            m.CollisionObject(m.Sphere(r), transform(m, np.eye(3), np.zeros(3)))
            for r in rng.uniform(0.05, 0.3, 60)
        ]
        mgr = manager(m, objects)
        contacts = []
        for _ in range(5):
            for obj in objects:
                obj.setTranslation(rng.uniform(-1, 1, 3))
                obj.computeAABB()
            mgr.update()
            callback = m.CollisionCallBackDefault()
            callback.data.request.num_max_contacts = 1000
            mgr.collide(callback)
            contacts.append([np.asarray(c.pos) for c in callback.data.result.getContacts()])
        rows.append(contacts)
    for ref, got in zip(*rows, strict=True):
        assert ref, "scene must contain contacts"
        same_point_sets(ref, got, ANALYTIC_TOL_M, "contact positions")
