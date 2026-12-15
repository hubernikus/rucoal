"""M1: shape utilities (bounding volumes, volume, centre of mass, inertia) match coal."""

from types import ModuleType

import numpy as np
import pytest
from _parity import ANALYTIC_TOL_M, REF, SHAPES, Obj, close, random_rotation, transform

MASS_PROPERTIES = [
    "computeVolume",
    "computeCOM",
    "computeMomentofInertia",
    "computeMomentofInertiaRelatedToCOM",
]


@pytest.mark.parametrize("name", SHAPES)
@pytest.mark.parametrize("prop", MASS_PROPERTIES)
def test_mass_properties(impl: ModuleType, name: str, prop: str) -> None:
    """Volume, centre of mass and inertia; nan where coal leaves them undefined."""
    ref, got = getattr(SHAPES[name](REF), prop)(), getattr(SHAPES[name](impl), prop)()
    # Closed-form expressions, rounding only.
    close(ref, got, ANALYTIC_TOL_M, f"{name} {prop}")


@pytest.mark.parametrize("name", SHAPES)
def test_local_aabb(impl: ModuleType, name: str) -> None:
    """ComputeLocalAABB fills aabb_local, aabb_center and aabb_radius."""
    ref, got = SHAPES[name](REF), SHAPES[name](impl)
    ref.computeLocalAABB()
    got.computeLocalAABB()
    close(ref.aabb_local.min_, got.aabb_local.min_, ANALYTIC_TOL_M, "min")
    close(ref.aabb_local.max_, got.aabb_local.max_, ANALYTIC_TOL_M, "max")
    close(ref.aabb_center, got.aabb_center, ANALYTIC_TOL_M, "center")
    close(ref.aabb_radius, got.aabb_radius, ANALYTIC_TOL_M, "radius")


@pytest.mark.parametrize("name", SHAPES)
def test_world_aabb(impl: ModuleType, name: str) -> None:
    """computeBV<AABB> of a rotated, translated shape, through CollisionObject.getAABB."""
    rng = np.random.default_rng(list(SHAPES).index(name))
    rot, pos = random_rotation(rng), rng.uniform(-1, 1, 3)
    boxes = []
    for m in (REF, impl):
        obj = m.CollisionObject(SHAPES[name](m), transform(m, rot, pos))
        obj.computeAABB()
        boxes.append(obj.getAABB())
    ref, got = boxes
    close(ref.min_, got.min_, ANALYTIC_TOL_M, "min")
    close(ref.max_, got.max_, ANALYTIC_TOL_M, "max")


def test_aabb_operations(impl: ModuleType) -> None:
    """AABB queries: overlap, containment, distance, merge, size and moves."""
    rng = np.random.default_rng(3)
    a_lo, b_lo = rng.uniform(-1, 0, (2, 3))
    a_hi, b_hi = a_lo + rng.uniform(0.2, 1, 3), b_lo + rng.uniform(0.2, 1, 3) + 0.8
    point = rng.uniform(-1, 1, 3)
    rot = random_rotation(rng)

    def run(m: ModuleType) -> list[Obj]:
        a, b = m.AABB(a_lo, a_hi), m.AABB(b_lo, b_hi)
        far = m.AABB(a_hi + 1.0, a_hi + 2.0)
        merged = a + b
        return [
            a.overlap(b),
            a.overlap(far),
            a.contain(point),
            merged.contain(a),
            a.distance(far),
            a.center(),
            a.volume(),
            a.width(),
            a.height(),
            a.depth(),
            merged.min_,
            merged.max_,
            m.AABB(point).min_,
            m.AABB(a_lo, a_hi, point).max_,
            m.translate(a, point).min_,
            m.rotate(a, rot).min_,
            m.rotate(a, rot).max_,
            a == m.AABB(a_lo, a_hi),
        ]

    for i, (ref, got) in enumerate(zip(run(REF), run(impl), strict=True)):
        close(ref, got, ANALYTIC_TOL_M, f"value {i}")
