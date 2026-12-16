"""M0: types, defaults and fields match coal."""

from types import ModuleType

import numpy as np
import pytest
from _parity import ANALYTIC_TOL_M, REF, SHAPES, Obj, close, random_rotation, transform

# Plain data: copying must not change a single bit.
EXACT = 0.0

REQUEST_FIELDS = [
    "gjk_tolerance",
    "gjk_max_iterations",
    "gjk_variant",
    "gjk_convergence_criterion",
    "gjk_convergence_criterion_type",
    "gjk_initial_guess",
    "cached_gjk_guess",
    "cached_support_func_guess",
    "epa_max_iterations",
    "epa_tolerance",
    "enable_timings",
]
DEFAULTS = [
    *(
        ("DistanceRequest", f)
        for f in [*REQUEST_FIELDS, "enable_signed_distance", "rel_err", "abs_err"]
    ),
    *(
        ("CollisionRequest", f)
        for f in [
            *REQUEST_FIELDS,
            "num_max_contacts",
            "enable_contact",
            "security_margin",
            "break_distance",
            "distance_upper_bound",
        ]
    ),
    *(("DistanceResult", f) for f in ["min_distance", "normal", "b1", "b2"]),
    ("CollisionResult", "distance_lower_bound"),
]


@pytest.mark.parametrize(("cls", "field"), DEFAULTS)
def test_default(impl: ModuleType, cls: str, field: str) -> None:
    """A default-constructed request or result has coal's default value."""
    close(getattr(getattr(REF, cls)(), field), getattr(getattr(impl, cls)(), field), EXACT, field)


@pytest.mark.parametrize("cls", ["DistanceResult", "CollisionResult"])
def test_result_starts_empty(impl: ModuleType, cls: str) -> None:
    """Fresh results hold no nearest points or contacts."""
    ref, got = getattr(REF, cls)(), getattr(impl, cls)()
    if cls == "DistanceResult":
        close(ref.getNearestPoint1(), got.getNearestPoint1(), EXACT, "p1")
        close(ref.getNearestPoint2(), got.getNearestPoint2(), EXACT, "p2")
    else:
        assert got.isCollision() == ref.isCollision()
        assert got.numContacts() == ref.numContacts()


def test_request_fields_round_trip(impl: ModuleType) -> None:
    """Request fields and enums read back what was set, as in coal."""
    rows = []
    for m in (REF, impl):
        values = {
            "gjk_tolerance": 1e-9,
            "gjk_max_iterations": 17,
            "gjk_variant": m.GJKVariant.NesterovAcceleration,
            "gjk_convergence_criterion": m.GJKConvergenceCriterion.Hybrid,
            "gjk_convergence_criterion_type": m.GJKConvergenceCriterionType.Absolute,
            "gjk_initial_guess": m.GJKInitialGuess.CachedGuess,
            "cached_gjk_guess": np.array([0.0, 1.0, 0.0]),
            "enable_signed_distance": False,
        }
        req = m.DistanceRequest()
        for field, value in values.items():
            setattr(req, field, value)
        creq = m.CollisionRequest(m.CollisionRequestFlag.CONTACT, 7)
        creq.security_margin = 0.01
        read = [getattr(req, field) for field in values]
        rows.append([*read, creq.num_max_contacts, creq.security_margin])
        for i, (value, got) in enumerate(zip(values.values(), read, strict=True)):
            close(value, got, EXACT, f"field {i}")
    for i, (ref, got) in enumerate(zip(*rows, strict=True)):
        close(ref, got, EXACT, f"value {i}")


@pytest.mark.parametrize(
    ("enum", "names"),
    [
        ("GJKVariant", ["DefaultGJK", "PolyakAcceleration", "NesterovAcceleration"]),
        ("GJKConvergenceCriterion", ["Default", "DualityGap", "Hybrid"]),
        ("GJKConvergenceCriterionType", ["Relative", "Absolute"]),
        ("GJKInitialGuess", ["DefaultGuess", "CachedGuess", "BoundingVolumeGuess"]),
        ("CollisionRequestFlag", ["CONTACT", "DISTANCE_LOWER_BOUND", "NO_REQUEST"]),
        ("OBJECT_TYPE", ["OT_UNKNOWN", "OT_BVH", "OT_GEOM", "OT_OCTREE", "OT_HFIELD"]),
    ],
)
def test_enum_values(impl: ModuleType, enum: str, names: list[str]) -> None:
    """Enums have coal's members and integer values."""
    for name in names:
        close(getattr(getattr(REF, enum), name), getattr(getattr(impl, enum), name), EXACT, name)


def test_transform(impl: ModuleType) -> None:
    """Transform3s construction, composition, inverse and point mapping."""
    rng = np.random.default_rng(0)
    r1, r2 = random_rotation(rng), random_rotation(rng)
    t1, t2 = rng.uniform(-1, 1, (2, 3))
    point = rng.uniform(-1, 1, 3)

    def run(m: ModuleType) -> list[Obj]:
        a, b = transform(m, r1, t1), transform(m, r2, t2)
        ab, inv = a * b, a.inverse()
        ident = m.Transform3s()
        moved = m.Transform3s.Identity()
        moved.setTranslation(t2)
        moved.setRotation(r2)
        return [
            a.getRotation(),
            a.getTranslation(),
            ab.getRotation(),
            ab.getTranslation(),
            inv.getRotation(),
            inv.getTranslation(),
            a.inverseTimes(b).getTranslation(),
            a.transform(point),
            ident.isIdentity(),
            a.isIdentity(),
            moved.getTranslation(),
            moved.getRotation(),
        ]

    for i, (ref, got) in enumerate(zip(run(REF), run(impl), strict=True)):
        # Matrix products round like Eigen only up to summation order.
        close(ref, got, ANALYTIC_TOL_M, f"value {i}")


@pytest.mark.parametrize(
    ("name", "fields"),
    [
        ("Sphere", ["radius"]),
        ("Box", ["halfSide"]),
        ("Capsule", ["radius", "halfLength"]),
        ("Cylinder", ["radius", "halfLength"]),
        ("Cone", ["radius", "halfLength"]),
        ("Ellipsoid", ["radii"]),
        ("Halfspace", ["n", "d"]),
        ("Plane", ["n", "d"]),
        ("TriangleP", ["a", "b", "c"]),
        ("Convex", ["num_points", "num_polygons"]),
    ],
)
def test_shape_fields(impl: ModuleType, name: str, fields: list[str]) -> None:
    """Shapes store their parameters and report coal's node and object types."""
    ref, got = SHAPES[name](REF), SHAPES[name](impl)
    for field in fields:
        close(getattr(ref, field), getattr(got, field), EXACT, field)
    close(ref.getNodeType(), got.getNodeType(), EXACT, "node type")
    close(ref.getObjectType(), got.getObjectType(), EXACT, "object type")


def test_convex_points(impl: ModuleType) -> None:
    """Convex keeps its vertices and polygons."""
    ref, got = SHAPES["Convex"](REF), SHAPES["Convex"](impl)
    close(ref.points(), got.points(), EXACT, "points")
    # The centre is the mean of the vertices, so only summation order may differ.
    close(ref.center, got.center, ANALYTIC_TOL_M, "center")
    for i in range(ref.num_polygons):
        polygon_ref, polygon_got = ref.polygons(i), got.polygons(i)
        close([polygon_ref[k] for k in range(3)], [polygon_got[k] for k in range(3)], EXACT, "")


@pytest.mark.parametrize("name", ["Halfspace", "Plane"])
def test_plane_normal_is_normalised(impl: ModuleType, name: str) -> None:
    """A non-unit normal is normalised and the offset scaled with it."""
    n = np.array([0.0, 3.0, 4.0])
    ref, got = getattr(REF, name)(n, 2.0), getattr(impl, name)(n, 2.0)
    close(ref.n, got.n, ANALYTIC_TOL_M, "n")
    close(ref.d, got.d, ANALYTIC_TOL_M, "d")


def test_box_from_vector(impl: ModuleType) -> None:
    """Box takes full side lengths, as three scalars or one vector."""
    close(REF.Box(np.array([1.0, 2.0, 3.0])).halfSide, impl.Box(1.0, 2.0, 3.0).halfSide, EXACT, "")
    close(REF.Box(1.0, 2.0, 3.0).halfSide, impl.Box(np.array([1.0, 2.0, 3.0])).halfSide, EXACT, "")


ABSTRACT = [
    "CollisionGeometry",
    "ShapeBase",
    "ConvexBase",
    "BVHModelBase",
    "CPUTimes",
    "CollisionCallBackBase",
    "DistanceCallBackBase",
    "BroadPhaseCollisionManager",
]


@pytest.mark.parametrize("name", ABSTRACT)
def test_abstract_constructor_raises_runtime_error(impl: ModuleType, name: str) -> None:
    """Classes Python cannot instantiate raise the reference's RuntimeError for any arguments."""
    for m in (REF, impl):
        cls = getattr(m, name)
        for args in [(), (1.0,), (None, 2)]:
            with pytest.raises(RuntimeError, match="cannot be instantiated from Python"):
                cls(*args)
        with pytest.raises(TypeError):
            cls(x=1)
