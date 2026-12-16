"""Pickling of rucoal's shapes and transforms."""

import copy
import pickle

import pytest

import rucoal


def shapes() -> list[rucoal.ShapeBase]:
    """One shape of every pickleable class."""
    return [
        rucoal.Sphere(0.4),
        rucoal.Box(0.6, 0.4, 0.8),
        rucoal.Ellipsoid(0.3, 0.45, 0.2),
        rucoal.Capsule(0.25, 0.7),
        rucoal.Cone(0.35, 0.7),
        rucoal.Cylinder(0.3, 0.6),
        rucoal.TriangleP([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
        rucoal.Halfspace([0.0, 0.0, 1.0], float("inf")),
        rucoal.Plane([0.0, 0.6, 0.8], -0.1),
    ]


@pytest.mark.parametrize("protocol", range(pickle.HIGHEST_PROTOCOL + 1))
def test_shapes_round_trip(protocol: int) -> None:
    """Every shape comes back equal and of its class under every protocol."""
    for s in shapes():
        s.setSweptSphereRadius(0.01)
        back = pickle.loads(pickle.dumps(s, protocol=protocol))  # noqa: S301 -- data pickled here
        assert type(back) is type(s)
        assert back == s
        assert back.getSweptSphereRadius() == pytest.approx(0.01, abs=0)


def test_changed_field_differs() -> None:
    """Equality sees the pickled fields, so a round trip is not trivially equal."""
    s = rucoal.Sphere(0.4)
    back = copy.deepcopy(s)
    back.radius = 0.5
    assert back != s


def test_transform_round_trip() -> None:
    """A transform comes back equal; copy and deepcopy use the same state."""
    tf = rucoal.Transform3s([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], [1.0, 2.0, 3.0])
    assert pickle.loads(pickle.dumps(tf)) == tf  # noqa: S301 -- data pickled here
    assert copy.copy(tf) == tf
    assert copy.deepcopy(tf) == tf


def test_bad_state_raises() -> None:
    """A truncated or foreign state is rejected, not half applied."""
    s = rucoal.Sphere(0.4)
    with pytest.raises(ValueError, match=r"."):
        s.__setstate__(b"\x93")
    with pytest.raises(ValueError, match=r"."):
        rucoal.Transform3s().__setstate__(s.__reduce__()[2])
    assert s == rucoal.Sphere(0.4)


def test_query_types_not_pickled() -> None:
    """Requests and results stay unpicklable, as in coal."""
    for cls in (rucoal.CollisionRequest, rucoal.DistanceResult):
        with pytest.raises(TypeError):
            pickle.dumps(cls())


def test_state_of_same_layout_rejected() -> None:
    """Shapes with the same fields do not load each other's state."""
    capsule = rucoal.Capsule(0.25, 0.7)
    for other in (rucoal.Cone(0.35, 0.7), rucoal.Cylinder(0.3, 0.6)):
        with pytest.raises(ValueError, match="Capsule"):
            capsule.__setstate__(other.__reduce__()[2])
    with pytest.raises(ValueError, match="Halfspace"):
        rucoal.Halfspace([1.0, 0.0, 0.0], 1.0).__setstate__(rucoal.Plane().__reduce__()[2])
    assert capsule == rucoal.Capsule(0.25, 0.7)


def test_negative_swept_radius_rejected() -> None:
    """A state with a negative swept-sphere radius fails like setSweptSphereRadius."""
    s = rucoal.Sphere(0.4)
    s.setSweptSphereRadius(0.01)
    state = s.__reduce__()[2]
    # MessagePack float64 0.01 -> -0.01: flip the sign bit after the 0xcb marker.
    i = state.index(b"\xcb\x3f\x84\x7a\xe1\x47\xae\x14\x7b")
    bad = state[: i + 1] + bytes([state[i + 1] | 0x80]) + state[i + 2 :]
    with pytest.raises(ValueError, match="positive"):
        s.__setstate__(bad)
    assert s.getSweptSphereRadius() == pytest.approx(0.01, abs=0)


@pytest.mark.parametrize("protocol", range(pickle.HIGHEST_PROTOCOL + 1))
def test_enums_round_trip(protocol: int) -> None:
    """Every member of every enum unpickles to itself under every protocol."""
    enums = [c for c in vars(rucoal).values() if isinstance(c, type) and "__int__" in vars(c)]
    assert rucoal.GJKVariant in enums
    for cls in enums:
        for member in (v for v in vars(cls).values() if type(v) is cls):
            assert pickle.loads(pickle.dumps(member, protocol=protocol)) is member  # noqa: S301 -- data pickled here
