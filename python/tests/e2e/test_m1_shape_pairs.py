"""M1: distance and collision between every pair of primitive shapes match coal."""

import itertools
from types import ModuleType

import numpy as np
import pytest
from _parity import (
    REF,
    SHAPES,
    UNBOUNDED,
    Obj,
    close,
    collision,
    gjk_tol,
    pair_tol,
    point_tol,
    random_rotation,
    scene,
    signed_distance,
    transform,
)

# Both unbounded: they always intersect unless parallel, so they get their own cases below.
PAIRS = [
    (a, b)
    for a, b in itertools.product(SHAPES, repeat=2)
    if not (a in UNBOUNDED and b in UNBOUNDED)
]
# coal 3.0.3 has no distance function for TriangleP against anything; collision works.
DISTANCE_PAIRS = [g for g in PAIRS if "TriangleP" not in g]
# Results that are unique for a placement and so compared: "normal", "points" (witnesses).
Unique = tuple[str, ...]


def compare_distance(
    impl: ModuleType, g: tuple[str, str], case: str, tfs: tuple[np.ndarray, ...], unique: Unique
) -> None:
    """Compare signed distance, and the normal and witness points where they are unique."""
    rot1, pos1, rot2, pos2 = tfs
    results = []
    for m in (REF, impl):
        shapes = [SHAPES[name](m) for name in g]
        req = m.DistanceRequest()
        d, res = signed_distance(
            m, shapes[0], transform(m, rot1, pos1), shapes[1], transform(m, rot2, pos2), req
        )
        results.append((d, res))
    (d_ref, ref), (d_got, got) = results
    tol = pair_tol(*g, REF.DistanceRequest())
    what = f"{g[0]}-{g[1]} {case}"
    close(d_ref, d_got, tol, f"{what} distance")
    close(ref.min_distance, got.min_distance, tol, f"{what} min_distance")
    if abs(d_ref) <= tol:
        return
    ptol = point_tol(tol)
    if "normal" in unique:
        close(ref.normal, got.normal, ptol, f"{what} normal")
    if "points" in unique:
        close(ref.getNearestPoint1(), got.getNearestPoint1(), ptol, f"{what} p1")
        close(ref.getNearestPoint2(), got.getNearestPoint2(), ptol, f"{what} p2")


def compare_collision(
    impl: ModuleType, g: tuple[str, str], case: str, tfs: tuple[np.ndarray, ...], unique: Unique
) -> bool:
    """Compare collision flag and the contact, where they are unique; return coal's flag."""
    rot1, pos1, rot2, pos2 = tfs
    results = []
    for m in (REF, impl):
        shapes = [SHAPES[name](m) for name in g]
        results.append(
            collision(m, shapes[0], transform(m, rot1, pos1), shapes[1], transform(m, rot2, pos2))
        )
    (hit_ref, ref), (hit_got, got) = results
    tol = pair_tol(*g, REF.CollisionRequest())
    what = f"{g[0]}-{g[1]} {case}"
    if case == "touching":
        # Touching is on the decision boundary; either answer is right.
        return hit_ref
    assert hit_got == hit_ref, what
    assert got.numContacts() == ref.numContacts(), what
    close(ref.distance_lower_bound, got.distance_lower_bound, tol, f"{what} lower bound")
    if not hit_ref:
        return hit_ref
    c_ref, c_got = ref.getContact(0), got.getContact(0)
    close(c_ref.penetration_depth, c_got.penetration_depth, tol, f"{what} depth")
    ptol = point_tol(tol)
    if "normal" in unique:
        close(c_ref.normal, c_got.normal, ptol, f"{what} normal")
    if "points" in unique:
        close(c_ref.pos, c_got.pos, ptol, f"{what} pos")
        close(c_ref.getNearestPoint1(), c_got.getNearestPoint1(), ptol, f"{what} p1")
        close(c_ref.getNearestPoint2(), c_got.getNearestPoint2(), ptol, f"{what} p2")
    return hit_ref


def standard_cases(g: tuple[str, str]) -> list[tuple[str, tuple[np.ndarray, ...], Unique]]:
    """Separated, touching, shallow, deep and coincident placements of a pair."""
    sc = scene(*g)
    cases = []
    for case, s in sc.offsets().items():
        tfs = (sc.r1, np.zeros(3), sc.r2, s * sc.direction)
        # Coincident centres of symmetric shapes have no unique direction.
        cases.append((case, tfs, () if case == "coincident" else ("normal", "points")))
    return cases


@pytest.mark.parametrize("g", DISTANCE_PAIRS, ids="-".join)
def test_distance(impl: ModuleType, g: tuple[str, str]) -> None:
    """Signed distance, witness points and normal for every pair and case."""
    for case, tfs, unique in standard_cases(g):
        compare_distance(impl, g, case, tfs, unique)


@pytest.mark.parametrize("g", PAIRS, ids="-".join)
def test_collide(impl: ModuleType, g: tuple[str, str]) -> None:
    """Collision flag and contact for every pair and case."""
    for case, tfs, unique in standard_cases(g):
        hit = compare_collision(impl, g, case, tfs, unique)
        if case != "touching":
            assert hit == (case in {"shallow", "deep", "coincident"}), f"scene {g} {case} is wrong"


def tilt(angle_rad: float) -> np.ndarray:
    """Rotation about the x axis."""
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


EYE = np.eye(3)
UNBOUNDED_CASES = [
    # Parallel (apart or overlapping) and tilted (always intersecting).
    ("Halfspace", "Halfspace", EYE, tilt(np.pi), np.array([0.0, 0.0, 0.5])),
    ("Halfspace", "Halfspace", EYE, tilt(0.3), np.array([0.0, 0.0, 0.5])),
    ("Plane", "Plane", EYE, EYE, np.array([0.0, 0.0, 0.5])),
    ("Plane", "Plane", EYE, tilt(0.3), np.array([0.0, 0.0, 0.5])),
    ("Plane", "Halfspace", EYE, EYE, np.array([0.0, 0.0, -0.5])),
    ("Plane", "Halfspace", EYE, EYE, np.array([0.0, 0.0, 0.5])),
    ("Halfspace", "Plane", EYE, tilt(0.3), np.array([0.0, 0.0, 0.5])),
]


@pytest.mark.parametrize("case", range(len(UNBOUNDED_CASES)))
def test_unbounded_pairs(impl: ModuleType, case: int) -> None:
    """Half-spaces and planes against each other, parallel and tilted."""
    a, b, rot1, rot2, pos2 = UNBOUNDED_CASES[case]
    tfs = (rot1, np.zeros(3), rot2, pos2)
    # Witness points on unbounded shapes are not unique; intersecting ones have no normal.
    compare_distance(impl, (a, b), f"case {case}", tfs, ())
    compare_collision(impl, (a, b), f"case {case}", tfs, ())


# (label, shape 1, shape 2, rotation 1, rotation 2, position 2). Witness points of these
# line and face contacts are not unique, so only distance, depth and normal are compared.
# Coincident spheres have no unique normal either.
EDGE_CASES = [
    ("parallel faces apart", "Box", "Box", EYE, EYE, np.array([0.0, 0.0, 0.85])),
    ("parallel faces overlap", "Box", "Box", EYE, EYE, np.array([0.1, 0.05, 0.75])),
    ("touching", "Box", "Box", EYE, EYE, np.array([0.0, 0.0, 0.8])),
    ("box over polytope", "Box", "Convex", EYE, EYE, np.array([0.0, 0.0, 0.85])),
    ("stacked cylinders", "Cylinder", "Cylinder", EYE, EYE, np.array([0.1, 0.0, 0.65])),
    ("parallel capsules", "Capsule", "Capsule", EYE, EYE, np.array([0.45, 0.0, 0.1])),
    ("coincident spheres", "Sphere", "Sphere", EYE, EYE, np.zeros(3)),
    ("box face in half-space", "Box", "Halfspace", EYE, EYE, np.array([0.0, 0.0, -0.39])),
    ("box edge on face", "Box", "Box", EYE, tilt(np.pi / 4), np.array([0.0, 0.0, 0.65])),
    ("cone on its side", "Cone", "Halfspace", tilt(np.pi / 2), EYE, np.array([0.0, 0.0, -0.36])),
]


@pytest.mark.parametrize("case", EDGE_CASES, ids=lambda c: c[0])
def test_edge_cases(impl: ModuleType, case: tuple[str, str, str, Obj, Obj, Obj]) -> None:
    """Hand-picked touching, parallel-face, line-contact and coincident placements."""
    label, a, b, rot1, rot2, pos2 = case
    tfs = (rot1, np.zeros(3), rot2, pos2)
    unique = () if label.startswith("coincident") else ("normal",)
    compare_distance(impl, (a, b), label, tfs, unique)
    compare_collision(impl, (a, b), label, tfs, unique)


THIN_SHAPES = {
    "flat box": lambda m: m.Box(0.6, 0.4, 1e-6),
    "flat cylinder": lambda m: m.Cylinder(0.3, 1e-6),
    "needle cone": lambda m: m.Cone(1e-6, 0.7),
    "zero-length capsule": lambda m: m.Capsule(0.25, 0.0),
}


@pytest.mark.parametrize("thin", THIN_SHAPES)
@pytest.mark.parametrize("other", ["Sphere", "Box", "Ellipsoid", "Halfspace"])
def test_degenerate_thin_shapes(impl: ModuleType, thin: str, other: str) -> None:
    """Near-degenerate shapes against round, flat and unbounded shapes."""
    rot = random_rotation(np.random.default_rng(len(thin) * 7 + len(other)))
    offset = np.array([0.05, -0.02, 0.5]) if other != "Halfspace" else np.array([0, 0, -0.1])
    rows = []
    for m in (REF, impl):
        g1, g2 = THIN_SHAPES[thin](m), SHAPES[other](m)
        tf1, tf2 = transform(m, rot, np.zeros(3)), transform(m, np.eye(3), offset)
        d, _ = signed_distance(m, g1, tf1, g2, tf2)
        hit, res = collision(m, g1, tf1, g2, tf2)
        rows.append((d, hit, res.getContact(0).penetration_depth if hit else np.nan))
    (d_ref, hit_ref, depth_ref), (d_got, hit_got, depth_got) = rows
    tol = gjk_tol(REF.DistanceRequest())
    close(d_ref, d_got, tol, "distance")
    if abs(d_ref) > tol:
        assert hit_got == hit_ref
        close(depth_ref, depth_got, tol, "depth")


GJK_PAIRS = [("Ellipsoid", "Box"), ("Convex", "Cylinder"), ("Cone", "Capsule")]
VARIANTS = ["DefaultGJK", "PolyakAcceleration", "NesterovAcceleration"]
CRITERIA = [
    (criterion, kind)
    for criterion in ["Default", "DualityGap", "Hybrid"]
    for kind in ["Relative", "Absolute"]
]
GUESSES = ["DefaultGuess", "CachedGuess", "BoundingVolumeGuess"]


Settings = tuple[str, tuple[str, str], str, float]


def solver_request(m: ModuleType, cls: str, settings: Settings) -> Obj:
    """Request of module m with GJK (variant, criterion, initial guess, tolerance)."""
    variant, criterion, guess, tol = settings
    req = getattr(m, cls)()
    req.gjk_variant = getattr(m.GJKVariant, variant)
    req.gjk_convergence_criterion = getattr(m.GJKConvergenceCriterion, criterion[0])
    req.gjk_convergence_criterion_type = getattr(m.GJKConvergenceCriterionType, criterion[1])
    req.gjk_initial_guess = getattr(m.GJKInitialGuess, guess)
    req.cached_gjk_guess = np.array([0.3, -1.0, 0.2])
    req.gjk_tolerance = tol
    req.epa_tolerance = tol
    return req


def compare_with_settings(impl: ModuleType, g: tuple[str, str], settings: Settings) -> None:
    """Distance and collision of a GJK pair under one solver setting."""
    tol = settings[3]
    sc = scene(*g)
    for case in ["separated", "shallow", "deep"]:
        s = sc.offsets()[case]
        rows = []
        for m in (REF, impl):
            g1, g2 = (SHAPES[n](m) for n in g)
            # BoundingVolumeGuess reads the local AABBs.
            g1.computeLocalAABB()
            g2.computeLocalAABB()
            tf1, tf2 = sc.tfs(m, s)
            dreq = solver_request(m, "DistanceRequest", settings)
            creq = solver_request(m, "CollisionRequest", settings)
            d, dres = signed_distance(m, g1, tf1, g2, tf2, dreq)
            hit, cres = collision(m, g1, tf1, g2, tf2, creq)
            rows.append((d, dres.getNearestPoint1(), dres.getNearestPoint2(), hit, cres))
        (d_ref, p1_ref, p2_ref, hit_ref, c_ref), (d_got, p1_got, p2_got, hit_got, c_got) = rows
        what = f"{g[0]}-{g[1]} {case} {settings}"
        close(d_ref, d_got, tol, f"{what} distance")
        close(p1_ref, p1_got, point_tol(tol), f"{what} p1")
        close(p2_ref, p2_got, point_tol(tol), f"{what} p2")
        assert hit_got == hit_ref, what
        if hit_ref:
            depth_ref = c_ref.getContact(0).penetration_depth
            close(depth_ref, c_got.getContact(0).penetration_depth, tol, f"{what} depth")


# Each pair is its own test, so an unported shape cannot hide a wrong result of another.
@pytest.mark.parametrize("g", GJK_PAIRS, ids="-".join)
@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("criterion", CRITERIA, ids="-".join)
def test_gjk_variant_and_criterion(
    impl: ModuleType, g: tuple[str, str], variant: str, criterion: tuple[str, str]
) -> None:
    """Every GJK variant with every convergence criterion."""
    compare_with_settings(impl, g, (variant, criterion, "DefaultGuess", 1e-6))


@pytest.mark.parametrize("g", GJK_PAIRS, ids="-".join)
@pytest.mark.parametrize("guess", GUESSES)
def test_gjk_initial_guess(impl: ModuleType, g: tuple[str, str], guess: str) -> None:
    """Every initial guess strategy reaches coal's result."""
    compare_with_settings(impl, g, ("DefaultGJK", ("Default", "Relative"), guess, 1e-6))


@pytest.mark.parametrize("g", GJK_PAIRS, ids="-".join)
@pytest.mark.parametrize("tol", [1e-4, 1e-9])
def test_gjk_tolerance(impl: ModuleType, g: tuple[str, str], tol: float) -> None:
    """Loose and tight GJK/EPA tolerances."""
    compare_with_settings(impl, g, ("DefaultGJK", ("Default", "Relative"), "DefaultGuess", tol))


MARGIN_PAIRS = [("Sphere", "Box"), ("Ellipsoid", "Cylinder"), ("Capsule", "Halfspace")]


@pytest.mark.parametrize("g", MARGIN_PAIRS, ids="-".join)
@pytest.mark.parametrize(
    ("case", "margin", "upper_bound"),
    [
        ("separated", 0.3, np.inf),
        ("separated", 0.1, np.inf),
        ("shallow", -0.02, np.inf),
        ("shallow", -0.005, np.inf),
        ("separated", 0.0, 0.1),
        ("separated", 0.0, 0.5),
    ],
)
def test_security_margin_and_upper_bound(
    impl: ModuleType, g: tuple[str, str], case: str, margin: float, upper_bound: float
) -> None:
    """Security margin widens or shrinks the collision test; the upper bound stops early."""
    sc = scene(*g)
    s = sc.offsets()[case]
    rows = []
    for m in (REF, impl):
        g1, g2 = (SHAPES[n](m) for n in g)
        tf1, tf2 = sc.tfs(m, s)
        req = m.CollisionRequest()
        req.security_margin = margin
        if np.isfinite(upper_bound):
            req.distance_upper_bound = upper_bound
        rows.append(collision(m, g1, tf1, g2, tf2, req))
    (hit_ref, ref), (hit_got, got) = rows
    tol = pair_tol(*g, REF.CollisionRequest())
    assert hit_got == hit_ref
    assert got.numContacts() == ref.numContacts()
    close(ref.distance_lower_bound, got.distance_lower_bound, tol, "lower bound")
    if hit_ref:
        close(ref.getContact(0).penetration_depth, got.getContact(0).penetration_depth, tol, "")
