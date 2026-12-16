"""Pickled shapes, transforms and bounding boxes come back equal, with coal's values."""

import copy
import pickle
from types import ModuleType

import numpy as np
import pytest
from _parity import REF, SHAPES, Obj, close, random_rotation, transform

EXACT = 0.0
FIELDS = ["radius", "halfSide", "halfLength", "radii", "a", "b", "c", "n", "d"]


def round_trip(obj: Obj, protocol: int) -> Obj:
    """Unpickled copy of obj."""
    return pickle.loads(pickle.dumps(obj, protocol=protocol))  # noqa: S301 -- data pickled here


def shape(m: ModuleType, name: str) -> Obj:
    """Test shape with a swept-sphere radius, so the shape base is pickled too."""
    s = SHAPES[name](m)
    s.setSweptSphereRadius(0.05)
    return s


@pytest.mark.parametrize("protocol", [0, pickle.DEFAULT_PROTOCOL, pickle.HIGHEST_PROTOCOL])
@pytest.mark.parametrize("name", list(SHAPES))
def test_shape(impl: ModuleType, name: str, protocol: int) -> None:
    """A shape survives pickling and keeps coal's fields."""
    ref, got = round_trip(shape(REF, name), protocol), round_trip(shape(impl, name), protocol)
    assert got == shape(impl, name)
    assert type(got) is getattr(impl, name)
    close(ref.getSweptSphereRadius(), got.getSweptSphereRadius(), EXACT, "swept radius")
    for field in FIELDS:
        if hasattr(ref, field):
            close(getattr(ref, field), getattr(got, field), EXACT, field)


@pytest.mark.parametrize("protocol", [0, pickle.HIGHEST_PROTOCOL])
def test_transform(impl: ModuleType, protocol: int) -> None:
    """A transform survives pickling with every bit of rotation and translation."""
    rng = np.random.default_rng(7)
    r, t = random_rotation(rng), rng.normal(size=3)
    ref = round_trip(transform(REF, r, t), protocol)
    got = round_trip(transform(impl, r, t), protocol)
    assert got == transform(impl, r, t)
    close(ref.getRotation(), got.getRotation(), EXACT, "rotation")
    close(ref.getTranslation(), got.getTranslation(), EXACT, "translation")


def test_aabb(impl: ModuleType) -> None:
    """A bounding box survives pickling."""
    lo, hi = np.array([-0.1, -0.2, -0.3]), np.array([0.4, 0.5, 0.6])
    ref = round_trip(REF.AABB(lo, hi), pickle.HIGHEST_PROTOCOL)
    got = round_trip(impl.AABB(lo, hi), pickle.HIGHEST_PROTOCOL)
    assert got == impl.AABB(lo, hi)
    close(ref.min_, got.min_, EXACT, "min_")
    close(ref.max_, got.max_, EXACT, "max_")


UNPICKLABLE = {
    "OcTree": lambda m: m.OcTree(0.1),
    "CollisionRequest": lambda m: m.CollisionRequest(),
    "DistanceResult": lambda m: m.DistanceResult(),
    "Contact": lambda m: m.Contact(),
    "CollisionObject": lambda m: m.CollisionObject(m.Sphere(1.0)),
    "DynamicAABBTreeCollisionManager": lambda m: m.DynamicAABBTreeCollisionManager(),
    "GJK": lambda m: m.GJK(10, 1e-6),
}


@pytest.mark.parametrize("name", UNPICKLABLE)
def test_unpicklable_raises_runtime_error(impl: ModuleType, name: str) -> None:
    """Classes without pickle support raise RuntimeError on pickling and copying."""
    for m in (REF, impl):
        obj = UNPICKLABLE[name](m)
        with pytest.raises(RuntimeError, match="Pickling of"):
            pickle.dumps(obj)
        with pytest.raises(RuntimeError, match="Pickling of"):
            copy.deepcopy(obj)


ENUMS = [
    "OBJECT_TYPE",
    "NODE_TYPE",
    "GJKInitialGuess",
    "GJKVariant",
    "GJKConvergenceCriterion",
    "GJKConvergenceCriterionType",
    "CollisionRequestFlag",
    "GJKStatus",
    "BVHModelType",
    "BVHBuildState",
    "ContactPatchDirection",
]


@pytest.mark.parametrize("protocol", [2, pickle.HIGHEST_PROTOCOL])
@pytest.mark.parametrize("name", ENUMS)
def test_enum(impl: ModuleType, name: str, protocol: int) -> None:
    """Every enum member survives pickling and copying as the same member, as in the reference."""
    members = [k for k, v in vars(getattr(impl, name)).items() if type(v) is getattr(impl, name)]
    assert members
    for member in members:
        for m in (REF, impl):
            value = getattr(getattr(m, name), member)
            for back in (round_trip(value, protocol), copy.deepcopy(value)):
                assert type(back) is type(value)
                assert back == value
                assert int(back) == int(getattr(getattr(REF, name), member))
