"""Dynamic AABB tree manager, default callbacks and their data."""

from typing import Any

import numpy as np
import pytest

import rucoal


def sphere_at(x: float) -> rucoal.CollisionObject:
    """Return a unit sphere object at x on the x axis."""
    return rucoal.CollisionObject(rucoal.Sphere(1.0), rucoal.Transform3s([x, 0.0, 0.0]))


def test_manager_bookkeeping() -> None:
    """Register, update, unregister and clear objects."""
    a, b, c = sphere_at(0.0), sphere_at(1.5), sphere_at(10.0)
    manager = rucoal.DynamicAABBTreeCollisionManager()
    assert isinstance(manager, rucoal.BroadPhaseCollisionManager)
    assert manager.empty()
    manager.registerObjects([a, b])
    manager.registerObject(c)
    manager.setup()
    assert manager.size() == len([a, b, c])
    assert {id(o) for o in manager.getObjects()} == {id(a), id(b), id(c)}
    collect = rucoal.CollisionCallBackCollect(5)
    manager.collide(collect)
    assert collect.numCollisionPairs() == 1
    pair = collect.getCollisionPairs()[0]
    assert collect.exist(pair)
    assert collect.exist(*pair)
    assert {id(o) for o in pair} == {id(a), id(b)}

    c.setTranslation([0.5, 0, 0])
    c.computeAABB()
    manager.update(c)
    manager.update([a, b])
    manager.update()
    manager.collide(collect)
    assert collect.numCollisionPairs() == len([(a, b), (a, c), (b, c)]), "init clears old pairs"

    manager.unregisterObject(c)
    assert manager.size() == len([a, b])
    manager.clear()
    assert manager.empty()
    untyped: Any = manager
    with pytest.raises(TypeError):
        untyped.update(a, b)


def test_collision_callback_default() -> None:
    """The default callback collides each candidate pair into its data until done."""
    a, b = sphere_at(0.0), sphere_at(1.5)
    callback = rucoal.CollisionCallBackDefault()
    assert isinstance(callback, rucoal.CollisionCallBackBase)
    assert callback.collide(a, b), "one contact reaches num_max_contacts"
    assert callback.data.done
    assert callback.data.result.numContacts() == 1
    callback.init()
    assert not callback.data.done
    assert callback.data.result.numContacts() == 0
    assert not callback(a, sphere_at(5.0))

    manager = rucoal.DynamicAABBTreeCollisionManager()
    manager.registerObjects([a, b])
    manager.setup()
    manager.collide(sphere_at(0.5), callback)
    assert callback.data.result.isCollision()


def test_data_attributes_are_shared_or_copied() -> None:
    """Getters share the stored request and result; setters copy their argument."""
    callback = rucoal.CollisionCallBackDefault()
    num_max_contacts = 7
    callback.data.request.num_max_contacts = num_max_contacts
    assert callback.data.request.num_max_contacts == num_max_contacts
    data = rucoal.CollisionData()
    data.done = True
    callback.data = data
    data.done = False
    assert callback.data.done
    request = rucoal.CollisionRequest()
    data.request = request
    request.num_max_contacts = 3
    assert data.request.num_max_contacts == 1
    data.clear()
    assert not data.done


def test_distance_callback_default() -> None:
    """The default distance callback writes the pair distance into the bound array."""
    a, b = sphere_at(0.0), sphere_at(3.0)
    callback = rucoal.DistanceCallBackDefault()
    assert isinstance(callback, rucoal.DistanceCallBackBase)
    dist = np.array([[np.inf]])
    assert not callback.distance(a, b, dist)
    assert dist[0, 0] == pytest.approx(1.0)
    assert callback(a, sphere_at(1.0), dist), "touching objects stop the query"
    with pytest.raises(TypeError):
        callback.distance(a, b, np.array([10]))
    assert rucoal.DistanceData().result.min_distance == np.finfo(np.float64).max

    manager = rucoal.DynamicAABBTreeCollisionManager()
    manager.registerObjects([a, b])
    manager.setup()
    other = rucoal.DynamicAABBTreeCollisionManager()
    other.registerObject(sphere_at(-4.0))
    other.setup()
    manager.distance(other, callback)
    assert callback.data.result.min_distance == pytest.approx(2.0)


def test_wrong_callbacks_raise() -> None:
    """Callbacks of the other query kind and the abstract bases are rejected."""
    manager: Any = rucoal.DynamicAABBTreeCollisionManager()
    manager.registerObject(sphere_at(0.0))
    with pytest.raises(TypeError):
        manager.collide(rucoal.DistanceCallBackDefault())
    with pytest.raises(TypeError):
        manager.distance(rucoal.CollisionCallBackCollect(1))
    with pytest.raises(TypeError):
        rucoal.CollisionCallBackBase()
    with pytest.raises(TypeError):
        rucoal.BroadPhaseCollisionManager()


def test_manager_reads_changed_boxes() -> None:
    """Changes to the box getAABB returns reach the manager on update."""
    a, b = sphere_at(0.0), sphere_at(10.0)
    manager = rucoal.DynamicAABBTreeCollisionManager()
    manager.registerObjects([a, b])
    manager.setup()
    a.getAABB().max_ = [8.5, 1, 1]
    manager.update()
    collect = rucoal.CollisionCallBackCollect(5)
    manager.collide(collect)
    assert collect.numCollisionPairs() == 0
    a.getAABB().expand(1.0)
    manager.update()
    manager.collide(collect)
    assert collect.numCollisionPairs() == 1
    a.computeAABB()
    manager.update()
    collect.init()
    manager.collide(collect)
    assert collect.numCollisionPairs() == 0
