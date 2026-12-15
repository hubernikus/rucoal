"""Shared scenes and comparisons for the coal parity tests."""

import functools
import math
from collections.abc import Callable
from types import ModuleType
from typing import Any

import coal  # ty: ignore[import-not-found] -- cmeel installs coal via a .pth path ty does not follow
import numpy as np

REF: ModuleType = coal

# An untyped coal or rucoal object: both modules ship without stubs for these names.
type Obj = Any

# Analytic code is ported line by line, so only rounding differs. Perturbing coal's inputs by
# a few ulp moves its analytic results by at most 2e-14 m (Sphere-Box, deep), so 1e-12 m
# leaves room for a different operation order and still catches a wrong formula or threshold.
ANALYTIC_TOL_M = 1e-12

UNBOUNDED = ("Halfspace", "Plane")
# coal's ShapeShapeDistancer specializations (internal/shape_shape_func.h) without GJK; every
# other pair, TriangleP-TriangleP included, goes through GJK/EPA. Collision of shapes runs the
# same distance code.
ANALYTIC_PAIRS = frozenset(
    frozenset(pair)
    for pair in [
        ("Box", "Halfspace"),
        ("Box", "Plane"),
        ("Box", "Sphere"),
        ("Capsule", "Capsule"),
        ("Capsule", "Halfspace"),
        ("Capsule", "Plane"),
        ("Cone", "Halfspace"),
        ("Cone", "Plane"),
        ("Cylinder", "Halfspace"),
        ("Cylinder", "Plane"),
        ("Sphere", "Halfspace"),
        ("Sphere", "Plane"),
        ("Sphere", "Sphere"),
        ("Sphere", "Cylinder"),
        ("Sphere", "Capsule"),
        ("Ellipsoid", "Halfspace"),
        ("Ellipsoid", "Plane"),
        ("Convex", "Halfspace"),
        ("Convex", "Plane"),
        ("TriangleP", "Halfspace"),
        ("TriangleP", "Plane"),
        ("TriangleP", "Sphere"),
        ("Plane", "Halfspace"),
        ("Plane", "Plane"),
        ("Halfspace", "Halfspace"),
    ]
)

OCTAHEDRON = np.array(
    [[0.3, 0, 0], [-0.3, 0, 0], [0, 0.25, 0], [0, -0.25, 0], [0, 0, 0.4], [0, 0, -0.35]]
)
OCTAHEDRON_TRIS = np.array(
    [[0, 2, 4], [2, 1, 4], [1, 3, 4], [3, 0, 4], [2, 0, 5], [1, 2, 5], [3, 1, 5], [0, 3, 5]]
)


def convex(m: ModuleType, points: np.ndarray, tris: np.ndarray) -> Obj:
    """Convex polytope from vertices and outward-oriented triangles."""
    # coal takes boost std::vector wrappers; rucoal may take plain lists instead.
    point_list = getattr(m, "StdVec_Vec3s", list)()
    tri_list = getattr(m, "StdVec_Triangle", list)()
    for p in points:
        point_list.append(np.asarray(p, dtype=float))
    for a, b, c in tris:
        tri_list.append(m.Triangle(int(a), int(b), int(c)))
    return m.Convex(point_list, tri_list)


def z_axis() -> np.ndarray:
    """Return unit z, the normal of the test half-space and plane."""
    return np.array([0.0, 0.0, 1.0])


SHAPES: dict[str, Callable[[ModuleType], Obj]] = {
    "Sphere": lambda m: m.Sphere(0.4),
    "Box": lambda m: m.Box(0.6, 0.4, 0.8),
    "Capsule": lambda m: m.Capsule(0.25, 0.7),
    "Cylinder": lambda m: m.Cylinder(0.3, 0.6),
    "Cone": lambda m: m.Cone(0.35, 0.7),
    "Ellipsoid": lambda m: m.Ellipsoid(0.3, 0.45, 0.2),
    "Convex": lambda m: convex(m, OCTAHEDRON, OCTAHEDRON_TRIS),
    "TriangleP": lambda m: m.TriangleP(
        np.array([-0.3, -0.2, 0.0]), np.array([0.4, -0.1, 0.05]), np.array([0.0, 0.35, -0.05])
    ),
    "Halfspace": lambda m: m.Halfspace(z_axis(), 0.0),
    "Plane": lambda m: m.Plane(z_axis(), 0.0),
}


def random_rotation(rng: np.random.Generator) -> np.ndarray:
    """Uniform random rotation matrix."""
    q = rng.normal(size=4)
    w, x, y, z = q / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def unit(v: np.ndarray) -> np.ndarray:
    """V scaled to length one."""
    return v / np.linalg.norm(v)


def transform(m: ModuleType, rotation: np.ndarray, translation: np.ndarray) -> Obj:
    """Transform3s of module m."""
    return m.Transform3s(np.asarray(rotation, dtype=float), np.asarray(translation, dtype=float))


def num(value: Obj) -> np.ndarray:
    """Float array of a scalar, vector, matrix, bool or enum, for comparison."""
    try:
        return np.asarray(value, dtype=float)
    except TypeError:
        return np.asarray(int(value), dtype=float)


def close(ref: Obj, got: Obj, tol: float, what: str) -> None:
    """Assert got matches the coal reference within tol (inf and nan must match exactly)."""
    np.testing.assert_allclose(num(got), num(ref), rtol=0, atol=tol, err_msg=what)


def same_point_sets(ref: list[np.ndarray], got: list[np.ndarray], tol: float, what: str) -> None:
    """Assert two point sets are equal up to order."""
    assert len(got) == len(ref), what
    for p in ref:
        gap = min((float(np.linalg.norm(np.asarray(q) - p)) for q in got), default=math.inf)
        assert gap <= tol, f"{what}: reference point {p} missing, nearest is {gap} m away"


def gjk_tol(request: Obj) -> float:
    """Distance tolerance of a GJK/EPA query: both runs stop within the request's tolerance."""
    return max(request.gjk_tolerance, request.epa_tolerance)


def point_tol(distance_tol: float) -> float:
    """Witness point and normal tolerance for a distance tolerance.

    Analytic results (tolerance ANALYTIC_TOL_M, as pair_tol returns) are exact up to rounding;
    GJK/EPA witness points and normals only converge with the square root of the distance gap.
    """
    return distance_tol if distance_tol == ANALYTIC_TOL_M else math.sqrt(distance_tol)


def pair_tol(name1: str, name2: str, request: Obj) -> float:
    """Distance tolerance for a shape pair: tight if coal solves it analytically."""
    return ANALYTIC_TOL_M if frozenset((name1, name2)) in ANALYTIC_PAIRS else gjk_tol(request)


def signed_distance(  # noqa: PLR0913, PLR0917 -- mirrors coal.distance arguments
    m: ModuleType, g1: Obj, tf1: Obj, g2: Obj, tf2: Obj, request: Obj | None = None
) -> tuple[float, Obj]:
    """Signed distance and the DistanceResult of module m."""
    result = m.DistanceResult()
    d = m.distance(g1, tf1, g2, tf2, request or m.DistanceRequest(), result)
    return d, result


def collision(  # noqa: PLR0913, PLR0917 -- mirrors coal.collide arguments
    m: ModuleType, g1: Obj, tf1: Obj, g2: Obj, tf2: Obj, request: Obj | None = None
) -> tuple[bool, Obj]:
    """Collision flag and the CollisionResult of module m."""
    result = m.CollisionResult()
    hit = m.collide(g1, tf1, g2, tf2, request or m.CollisionRequest(), result)
    return bool(hit), result


class Scene:
    """Two shapes, the first at the origin and the second at offset s along a direction."""

    def __init__(self, name1: str, name2: str, seed: int) -> None:
        """Random rotations and a direction that separates the shapes as s grows."""
        rng = np.random.default_rng(seed)
        self.r1, self.r2 = random_rotation(rng), random_rotation(rng)
        d = 0.5 * unit(rng.normal(size=3))
        # An unbounded shape only separates along its own normal.
        if name1 in UNBOUNDED:
            d += self.r1 @ z_axis()
        if name2 in UNBOUNDED:
            d -= self.r2 @ z_axis()
        self.direction = unit(d)
        self.names = (name1, name2)

    def tfs(self, m: ModuleType, s: float) -> tuple[Obj, Obj]:
        """Return transforms of both shapes with the second at offset s."""
        return transform(m, self.r1, np.zeros(3)), transform(m, self.r2, s * self.direction)

    @functools.cached_property
    def touch(self) -> float:
        """Offset at which the shapes touch, by bisection on coal's collision flag."""
        g1, g2 = (SHAPES[n](REF) for n in self.names)

        def hit(s: float) -> bool:
            # Distance is not defined for every pair (TriangleP), collision is.
            tf1, tf2 = self.tfs(REF, s)
            return collision(REF, g1, tf1, g2, tf2)[0]

        lo, hi = 0.0, 0.5
        while hit(hi):
            lo, hi = hi, 2 * hi
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if hit(mid) else (lo, mid)
        return hi

    def offsets(self) -> dict[str, float]:
        """Offsets of the standard cases."""
        return {
            "separated": self.touch + 0.25,
            "touching": self.touch,
            "shallow": self.touch - 0.01,
            "deep": 0.5 * self.touch,
            "coincident": 0.0,
        }


@functools.cache
def scene(name1: str, name2: str) -> Scene:
    """Return the cached scene of a shape pair, seeded by the pair so it never changes."""
    names = list(SHAPES)
    return Scene(name1, name2, seed=len(names) * names.index(name1) + names.index(name2))
