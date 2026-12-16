"""Corrupt and truncated pickles raise Python exceptions, never a panic or an abort."""

import contextlib
import pickle
from collections.abc import Callable
from typing import Any

import pytest

import rucoal

TETRA_V = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
TETRA_T = [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]]
HEIGHTS = [[0.1, 0.2, 0.0], [0.3, -0.2, 0.1]]


def bvh[T: rucoal.BVHModelBase](cls: type[T]) -> T:
    """Return a built tetrahedron."""
    m = cls()
    m.beginModel(len(TETRA_T), len(TETRA_V))
    m.addVertices(TETRA_V)
    m.addTriangles(TETRA_T)
    m.endModel()
    return m


def convex() -> rucoal.Convex:
    """Return a tetrahedron with its polygons."""
    return rucoal.Convex(TETRA_V, [rucoal.Triangle(*t) for t in TETRA_T])


PICKLEABLE: dict[str, Callable[[], Any]] = {
    "AABB": lambda: rucoal.AABB([0.0, 0.0, 0.0], [1.0, 2.0, 3.0]),
    "Transform3s": lambda: rucoal.Transform3s(
        [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], [1.0, 2.0, 3.0]
    ),
    "Sphere": lambda: rucoal.Sphere(0.4),
    "Box": lambda: rucoal.Box(0.6, 0.4, 0.8),
    "Ellipsoid": lambda: rucoal.Ellipsoid(0.3, 0.45, 0.2),
    "Capsule": lambda: rucoal.Capsule(0.25, 0.7),
    "Cone": lambda: rucoal.Cone(0.35, 0.7),
    "Cylinder": lambda: rucoal.Cylinder(0.3, 0.6),
    "TriangleP": lambda: rucoal.TriangleP([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
    "Halfspace": lambda: rucoal.Halfspace([0.0, 0.0, 1.0], 0.5),
    "Plane": lambda: rucoal.Plane([0.0, 0.6, 0.8], -0.1),
    "Convex": convex,
    "BVHModelOBB": lambda: bvh(rucoal.BVHModelOBB),
    "BVHModelOBBRSS": lambda: bvh(rucoal.BVHModelOBBRSS),
    "HeightFieldAABB": lambda: rucoal.HeightFieldAABB(2.0, 1.0, HEIGHTS),
    "HeightFieldOBBRSS": lambda: rucoal.HeightFieldOBBRSS(2.0, 1.0, HEIGHTS),
}


def mutations(data: bytes) -> list[bytes]:
    """Every truncation of data, and data with each bit flipped and each byte set to 0 or 255."""
    out = [data[:n] for n in range(len(data))]
    for i, byte in enumerate(data):
        values = [byte ^ (1 << bit) for bit in range(8)] + [0x00, 0xFF]
        out.extend(data[:i] + bytes([v]) + data[i + 1 :] for v in values)
    return out


HEIGHT_FIELDS = (rucoal.HeightFieldAABB, rucoal.HeightFieldOBBRSS)


def use(obj: Any) -> None:  # noqa: ANN401 -- any pickleable class
    """Read every field of an unpickled object and follow the indices it holds.

    Values that load but make no sense, such as a NaN radius, are not checked: a constructor
    takes them too, and queries on them may fail debug assertions.
    """
    repr(obj)
    _ = obj == obj  # noqa: PLR0124 -- comparison reads every field
    pickle.loads(pickle.dumps(obj))  # noqa: S301 -- data pickled here
    if isinstance(obj, rucoal.CollisionGeometry):
        obj.computeLocalAABB()
        obj.computeVolume()
        obj.computeCOM()
    if isinstance(obj, rucoal.ConvexBase):
        for i in range(obj.num_points):
            obj.point(i)
            obj.neighbors(i)
    if isinstance(obj, rucoal.Convex):
        for i in range(obj.num_polygons):
            obj.polygons(i)
    if isinstance(obj, rucoal.BVHModelBase):
        obj.makeParentRelative()
    if isinstance(obj, HEIGHT_FIELDS):
        obj.updateHeights(obj.getHeights())


def load_or_raise(load: Callable[[], object]) -> None:
    """Run load and use its result; a Python exception is fine, a panic is not."""
    with contextlib.suppress(Exception):
        use(load())


@pytest.mark.parametrize("name", list(PICKLEABLE))
def test_corrupt_state_raises(name: str) -> None:
    """__setstate__ with a mutated state raises or loads a usable object."""
    obj = PICKLEABLE[name]()
    state = obj.__reduce__()[2]
    for bad in mutations(state):
        target = PICKLEABLE[name]()
        load_or_raise(lambda target=target, bad=bad: (target.__setstate__(bad), target)[1])


@pytest.mark.parametrize("name", list(PICKLEABLE))
def test_truncated_pickle_raises(name: str) -> None:
    """pickle.loads of every truncation of a pickle, under every protocol, raises.

    Bit flips are fed to __setstate__ above: flipped module and class names in a whole
    pickle only exercise the import system.
    """
    for protocol in range(pickle.HIGHEST_PROTOCOL + 1):
        data = pickle.dumps(PICKLEABLE[name](), protocol)
        for n in range(len(data)):
            with pytest.raises(Exception, match=r"."):
                pickle.loads(data[:n])  # noqa: S301 -- corrupt data is the point


@pytest.mark.parametrize("name", list(PICKLEABLE))
def test_corrupt_pickle_state_raises(name: str) -> None:
    """pickle.loads of a pickle whose state is mutated raises or loads a usable object."""
    obj = PICKLEABLE[name]()
    data = pickle.dumps(obj, pickle.HIGHEST_PROTOCOL)
    state = obj.__reduce__()[2]
    head, tail = data.split(state)
    for bad_state in mutations(state):
        # The state keeps its length so the pickle framing stays intact.
        if len(bad_state) != len(state):
            continue
        bad = head + bad_state + tail
        load_or_raise(lambda bad=bad: pickle.loads(bad))  # noqa: S301 -- corrupt data is the point


def test_huge_length_raises() -> None:
    """A length field far beyond the input is rejected without allocating it."""
    m = bvh(rucoal.BVHModelOBB)
    state = m.__reduce__()[2]
    # msgpack array32 and bin32 headers claiming 2**32 - 1 elements, then nothing.
    for header in [b"\xdd\xff\xff\xff\xff", b"\xc6\xff\xff\xff\xff", b"\xdb\xff\xff\xff\xff"]:
        for cut in range(1, len(state)):
            with pytest.raises(ValueError, match=r"."):
                rucoal.BVHModelOBB().__setstate__(state[:cut] + header)
