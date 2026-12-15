"""rucoal's math, shape and query types must construct and default like coal's."""

from collections.abc import Callable
from typing import Any

import coal  # ty: ignore[import-not-found] -- cmeel installs coal via a .pth path ty does not follow
import numpy as np
import pytest

import rucoal

TOLERANCE_M = 1e-12


def same(actual: object, expected: object) -> None:
    """Values are equal element by element, NaN equal to NaN."""
    np.testing.assert_array_equal(
        np.asarray(actual, dtype=float), np.asarray(expected, dtype=float)
    )


def close(actual: object, expected: object) -> None:
    """Values agree within the analytic parity tolerance."""
    np.testing.assert_allclose(
        np.asarray(actual, dtype=float), np.asarray(expected, dtype=float), rtol=0, atol=TOLERANCE_M
    )


def both(build: Callable[[Any], Any]) -> tuple[Any, Any]:
    """Run `build` on rucoal and on coal."""
    return build(rucoal), build(coal)


def rotation(axis: list[float], angle_rad: float) -> list[list[float]]:
    """Rotation matrix about `axis` by Rodrigues' formula."""
    k = np.asarray(axis) / np.linalg.norm(axis)
    kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return (np.eye(3) + np.sin(angle_rad) * kx + (1 - np.cos(angle_rad)) * kx @ kx).tolist()


def coal_args(args: tuple[Any, ...]) -> tuple[Any, ...]:
    """Convert lists to the numpy arrays coal's Eigen arguments need."""
    return tuple(np.array(a, dtype=float) if isinstance(a, list) else a for a in args)


R1 = rotation([0.3, -1.0, 0.5], 0.7)
T1 = [0.1, -0.2, 0.3]
R2 = rotation([1.0, 2.0, 3.0], -2.1)
T2 = [-1.0, 0.5, 2.0]


def assert_same_transform(actual: Any, expected: Any) -> None:  # noqa: ANN401 -- coal and rucoal objects
    """Rotation and translation agree within tolerance."""
    close(actual.getRotation(), expected.getRotation())
    close(actual.getTranslation(), expected.getTranslation())


@pytest.mark.parametrize(
    "args",
    [(), (R1, T1), (R1,), (T1,)],
    ids=["identity", "rotation-translation", "rotation", "translation"],
)
def test_transform_constructors(args: tuple[list, ...]) -> None:
    """Every non-quaternion constructor stores the same rotation and translation."""
    ours = rucoal.Transform3s(*args)
    theirs = coal.Transform3s(*coal_args(args))
    same(ours.getRotation(), theirs.getRotation())
    same(ours.getTranslation(), theirs.getTranslation())
    assert ours.isIdentity() == theirs.isIdentity()
    copy = rucoal.Transform3s(ours)
    assert copy == ours
    assert copy is not ours


def test_transform_operations() -> None:
    """Products, inverses and point transforms match coal."""
    ours = [rucoal.Transform3s(R1, T1), rucoal.Transform3s(R2, T2)]
    theirs = [
        coal.Transform3s(np.array(R1), np.array(T1)),
        coal.Transform3s(np.array(R2), np.array(T2)),
    ]
    assert_same_transform(ours[0] * ours[1], theirs[0] * theirs[1])
    assert_same_transform(ours[0].inverse(), theirs[0].inverse())
    assert_same_transform(ours[0].inverseTimes(ours[1]), theirs[0].inverseTimes(theirs[1]))
    point = [0.4, -0.6, 1.2]
    close(ours[1].transform(point), theirs[1].transform(np.array(point)))
    assert (ours[0] * ours[0].inverse()).isIdentity(1e-9)

    ours[0] *= ours[1]
    theirs[0] *= theirs[1]
    assert_same_transform(ours[0], theirs[0])
    assert_same_transform(ours[1].inverseInPlace(), theirs[1].inverseInPlace())
    assert_same_transform(ours[1], theirs[1])
    alias = ours[1]
    alias *= alias
    assert_same_transform(alias, theirs[1] * theirs[1])


def test_transform_setters() -> None:
    """Setters replace rotation and translation like coal's."""
    ours, theirs = both(lambda m: m.Transform3s())
    for tf, convert in ((ours, list), (theirs, np.array)):
        tf.setRotation(convert(R1))
        tf.setTranslation(convert(T1))
    assert_same_transform(ours, theirs)
    for tf, convert in ((ours, list), (theirs, np.array)):
        tf.setTransform(convert(R2), convert(T2))
    assert_same_transform(ours, theirs)
    ours.setIdentity()
    assert ours == rucoal.Transform3s.Identity()
    assert ours != rucoal.Transform3s(T1)


SHAPES: list[tuple[str, tuple[Any, ...], list[str]]] = [
    ("Sphere", (0.3,), ["radius"]),
    ("Box", (0.1, 0.2, 0.3), ["halfSide"]),
    ("Box", ([0.4, 0.5, 0.6],), ["halfSide"]),
    ("Ellipsoid", (0.1, 0.2, 0.3), ["radii"]),
    ("Ellipsoid", ([0.4, 0.5, 0.6],), ["radii"]),
    ("Capsule", (0.1, 0.5), ["radius", "halfLength"]),
    ("Cone", (0.2, 0.7), ["radius", "halfLength"]),
    ("Cylinder", (0.3, 0.9), ["radius", "halfLength"]),
    ("TriangleP", ([0, 0, 0], [1, 0, 0], [0, 1, 0]), ["a", "b", "c"]),
    ("Halfspace", ([0, 0, 2.0], 4.0), ["n", "d"]),
    ("Halfspace", (0.0, 3.0, 4.0, 10.0), ["n", "d"]),
    ("Halfspace", ([0, 0, 0], 1.0), ["n", "d"]),
    ("Halfspace", (), ["n", "d"]),
    ("Plane", ([1.0, 1.0, 0], 2.0), ["n", "d"]),
    ("Plane", (2.0, 0.0, 0.0, -1.0), ["n", "d"]),
    ("Plane", ([0, 0, 0], 1.0), ["n", "d"]),
    ("Plane", (), ["n", "d"]),
]


@pytest.mark.parametrize(("name", "args", "fields"), SHAPES)
def test_shape_fields(name: str, args: tuple[Any, ...], fields: list[str]) -> None:
    """Constructors store and normalise fields like coal; ShapeBase data matches."""
    ours = getattr(rucoal, name)(*args)
    theirs = getattr(coal, name)(*coal_args(args))
    for field in fields:
        same(getattr(ours, field), getattr(theirs, field))
    assert ours.getSweptSphereRadius() == theirs.getSweptSphereRadius()
    assert int(ours.getNodeType()) == int(theirs.getNodeType())
    assert int(ours.getObjectType()) == int(theirs.getObjectType())
    for shape in (ours, theirs):
        shape.setSweptSphereRadius(0.25)
        with pytest.raises(ValueError, match="Swept-sphere radius must be positive"):
            shape.setSweptSphereRadius(-1.0)
    assert ours.getSweptSphereRadius() == theirs.getSweptSphereRadius()
    for copy in (ours.clone(), getattr(rucoal, name)(ours)):
        assert copy == ours
        assert copy is not ours


def test_shape_setters() -> None:
    """Fields are writable like coal's."""
    ours, theirs = both(lambda m: m.Capsule(0.1, 0.2))
    for shape in (ours, theirs):
        shape.radius = 0.5
        shape.halfLength = 0.7
    same([ours.radius, ours.halfLength], [theirs.radius, theirs.halfLength])
    box = rucoal.Box()
    box.halfSide = [1.0, 2.0, 3.0]
    assert box.halfSide == [1.0, 2.0, 3.0]


@pytest.mark.parametrize(
    "name",
    [
        "OBJECT_TYPE",
        "NODE_TYPE",
        "GJKInitialGuess",
        "GJKVariant",
        "GJKConvergenceCriterion",
        "GJKConvergenceCriterionType",
        "CollisionRequestFlag",
    ],
)
def test_enum_values(name: str) -> None:
    """Every coal enum value exists with the same integer."""
    for value_name, value in getattr(coal, name).names.items():
        assert int(getattr(getattr(rucoal, name), value_name)) == int(value)


QUERY_REQUEST_FIELDS = [
    "gjk_tolerance",
    "gjk_max_iterations",
    "cached_gjk_guess",
    "cached_support_func_guess",
    "epa_max_iterations",
    "epa_tolerance",
    "enable_timings",
]
QUERY_REQUEST_ENUMS = [
    "gjk_variant",
    "gjk_convergence_criterion",
    "gjk_convergence_criterion_type",
    "gjk_initial_guess",
]


def assert_same_fields(ours: object, theirs: object, fields: list[str]) -> None:
    """Assert the listed attributes are equal."""
    for field in fields:
        same(getattr(ours, field), getattr(theirs, field))


def assert_same_query_request(ours: object, theirs: object) -> None:
    """QueryRequest attributes are equal, including the deprecated one."""
    assert_same_fields(ours, theirs, QUERY_REQUEST_FIELDS)
    for field in QUERY_REQUEST_ENUMS:
        assert int(getattr(ours, field)) == int(getattr(theirs, field))
    assert_deprecated_same(ours, theirs, "enable_cached_gjk_guess")


def assert_deprecated_same(ours: object, theirs: object, field: str) -> None:
    """Assert a deprecated attribute warns on read in both and has the same value."""
    with pytest.warns(DeprecationWarning, match=field):
        expected = getattr(theirs, field)
    with pytest.warns(DeprecationWarning, match=field):
        actual = getattr(ours, field)
    assert actual == expected


@pytest.mark.parametrize(
    "build",
    [
        lambda m: m.CollisionRequest(),
        lambda m: m.CollisionRequest(m.CollisionRequestFlag.CONTACT, 3),
        lambda m: m.CollisionRequest(m.CollisionRequestFlag.DISTANCE_LOWER_BOUND, 2),
        lambda m: m.CollisionRequest(m.CollisionRequestFlag.NO_REQUEST, 1),
    ],
    ids=["default", "contact", "lower-bound", "no-request"],
)
def test_collision_request_defaults(build: Callable[[Any], Any]) -> None:
    """Collision request defaults match coal for every constructor."""
    ours, theirs = both(build)
    assert_same_query_request(ours, theirs)
    fields = ["num_max_contacts", "enable_contact", "security_margin", "break_distance"]
    assert_same_fields(ours, theirs, [*fields, "distance_upper_bound"])
    assert_deprecated_same(ours, theirs, "enable_distance_lower_bound")


@pytest.mark.parametrize(
    "build",
    [
        lambda m: m.DistanceRequest(),
        lambda m: m.DistanceRequest(False),  # noqa: FBT003 -- coal's positional API
        lambda m: m.DistanceRequest(True, 0.0),  # noqa: FBT003 -- coal's positional API
        lambda m: m.DistanceRequest(False, 0.1, 0.2),  # noqa: FBT003 -- coal's positional API
    ],
    ids=["default", "nearest-points", "two-args", "three-args"],
)
def test_distance_request_defaults(build: Callable[[Any], Any]) -> None:
    """Distance request defaults match coal for every constructor."""
    ours, theirs = both(build)
    assert_same_query_request(ours, theirs)
    assert_same_fields(ours, theirs, ["enable_signed_distance", "rel_err", "abs_err"])
    assert_deprecated_same(ours, theirs, "enable_nearest_points")


def test_request_setters() -> None:
    """Request attributes are writable like coal's, enums included."""
    ours, theirs = both(lambda m: m.DistanceRequest())
    for request, module in ((ours, rucoal), (theirs, coal)):
        request.gjk_variant = module.GJKVariant.NesterovAcceleration
        request.gjk_initial_guess = module.GJKInitialGuess.CachedGuess
        request.gjk_tolerance = 1e-9
        request.epa_max_iterations = 7
        request.rel_err = 0.3
        with pytest.warns(DeprecationWarning, match="enable_nearest_points"):
            request.enable_nearest_points = False
    assert_same_query_request(ours, theirs)
    assert_same_fields(ours, theirs, ["rel_err"])
    assert_deprecated_same(ours, theirs, "enable_nearest_points")


def assert_same_query_result(ours: Any, theirs: Any) -> None:  # noqa: ANN401 -- coal and rucoal objects
    """QueryResult attributes are equal."""
    assert_same_fields(ours, theirs, ["cached_gjk_guess", "cached_support_func_guess"])
    assert_same_fields(ours.timings, theirs.timings, ["wall", "user", "system"])


def test_collision_result_contacts() -> None:
    """Collision result defaults and contact handling match coal."""
    ours, theirs = both(lambda m: m.CollisionResult())
    assert_same_query_result(ours, theirs)
    assert_same_fields(ours, theirs, ["distance_lower_bound"])
    for result in (ours, theirs):
        assert not result.isCollision()
        with pytest.raises(ValueError, match="number of contacts is zero"):
            result.getContact(0)
    for result, module in ((ours, rucoal), (theirs, coal)):
        for b1 in (3, 5):
            contact = module.Contact()
            contact.b1 = b1
            contact.penetration_depth = 0.1 * b1
            result.addContact(contact)
    assert ours.numContacts() == theirs.numContacts() == 2  # noqa: PLR2004 -- two contacts added
    assert ours.getContact(9).b1 == theirs.getContact(9).b1
    same(
        [c.penetration_depth for c in ours.getContacts()],
        [c.penetration_depth for c in theirs.getContacts()],
    )
    for result in (ours, theirs):
        result.distance_lower_bound = 0.5
        result.clear()
    assert ours.numContacts() == theirs.numContacts() == 0
    assert_same_fields(ours, theirs, ["distance_lower_bound"])


def test_contact_defaults() -> None:
    """Contact defaults match coal: no indices, NaN geometry, maximal depth."""
    ours, theirs = both(lambda m: m.Contact())
    # coal cannot read nearest_points (no converter for std::array); compare via the getters.
    assert_same_fields(ours, theirs, ["b1", "b2", "normal", "pos", "penetration_depth"])
    same(ours.getNearestPoint1(), theirs.getNearestPoint1())
    same(ours.getNearestPoint2(), theirs.getNearestPoint2())


def test_distance_result_defaults() -> None:
    """Distance result defaults and clear match coal."""
    ours, theirs = both(lambda m: m.DistanceResult())
    # coal cannot read nearest_points (no converter for std::array); compare via the getters.
    fields = ["min_distance", "normal", "b1", "b2"]
    assert_same_query_result(ours, theirs)
    assert_same_fields(ours, theirs, fields)
    for result in (ours, theirs):
        result.min_distance = 0.1
        result.b1 = 4
        result.clear()
    assert_same_fields(ours, theirs, fields)
    same(ours.getNearestPoint1(), theirs.getNearestPoint1())
    same(ours.getNearestPoint2(), theirs.getNearestPoint2())
    same(ours.nearest_points, [theirs.getNearestPoint1(), theirs.getNearestPoint2()])


def test_shapes_derive_from_coal_bases() -> None:
    """Every shape is a ShapeBase and a CollisionGeometry, which cannot be built directly."""
    for name in ["Sphere", "Box", "Capsule", "Cone", "Cylinder", "Ellipsoid", "TriangleP"]:
        for m in (rucoal, coal):
            shape = getattr(m, name)()
            assert isinstance(shape, m.ShapeBase), name
            assert isinstance(shape, m.CollisionGeometry), name
            assert isinstance(shape.clone(), getattr(m, name)), name
    for m in (rucoal, coal):
        with pytest.raises(Exception):  # noqa: B017, PT011 -- coal raises RuntimeError, rucoal TypeError
            m.ShapeBase()


def test_triangle() -> None:
    """Triangle indices, defaults, setters and equality match coal."""
    r, c = both(lambda m: m.Triangle(1, 2, 3))
    assert [r[i] for i in range(3)] == [c[i] for i in range(3)]
    r[1], c[1] = 7, 7
    r.set(4, r[1], 6)
    c.set(4, c[1], 6)
    assert [r[i] for i in range(3)] == [c[i] for i in range(3)]
    assert r.size() == c.size()
    dr, dc = both(lambda m: m.Triangle())
    assert [dr[i] for i in range(3)] == [dc[i] for i in range(3)]
    assert rucoal.Triangle(1, 2, 3) == rucoal.Triangle(rucoal.Triangle(1, 2, 3))
    with pytest.raises(IndexError):
        r[3]


def test_module_level_request_flags() -> None:
    """CollisionRequestFlag values are module attributes too, as in coal."""
    for name in ["CONTACT", "DISTANCE_LOWER_BOUND", "NO_REQUEST"]:
        assert int(getattr(rucoal, name)) == int(getattr(coal, name))


@pytest.mark.parametrize("cls", ["CollisionResult", "DistanceResult"])
def test_update_guess(cls: str) -> None:
    """Requests take the result's guesses only when cached guesses are on, as in coal."""
    for m in (rucoal, coal):
        result = getattr(m, cls)()
        result.cached_gjk_guess = np.array([0.0, 0.0, 2.0])
        request = m.DistanceRequest()
        request.updateGuess(result)
        same(request.cached_gjk_guess, [1.0, 0.0, 0.0])
        request.gjk_initial_guess = m.GJKInitialGuess.CachedGuess
        request.updateGuess(result)
        same(request.cached_gjk_guess, [0.0, 0.0, 2.0])
        same(request.cached_support_func_guess, [-1, -1])


def test_cpu_times_clear() -> None:
    """CPUTimes.clear resets the times to zero."""
    times = rucoal.CollisionResult().timings
    times.clear()
    same([times.wall, times.user, times.system], [0.0, 0.0, 0.0])
