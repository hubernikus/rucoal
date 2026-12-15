"""Bindings of gjk.rs: MinkowskiDiff, GJK and GJKStatus."""

import pytest

import rucoal

X = [1.0, 0.0, 0.0]
# A box of side 1 against a sphere of radius 0.5 at x = 2 m: GJK sees the sphere as its
# centre, 1.5 m from the box, and needs 3 iterations.
RAY = [-1.5, 0.0, 0.0]
ITERATIONS = 3
EARLY_BREAK_DISTANCE_M = 0.9828142227435026
MAX_ITERATIONS = 128
TOLERANCE = 1e-6


def box_sphere(x: float) -> rucoal.MinkowskiDiff:
    """Return a unit box at the origin and a sphere of radius 0.5 at (x, 0.1, 0)."""
    md = rucoal.MinkowskiDiff()
    tf1 = rucoal.Transform3s.Identity()
    tf1.setTranslation([x, 0.1, 0.0])
    md.set(rucoal.Box(1.0, 1.0, 1.0), rucoal.Sphere(0.5), rucoal.Transform3s.Identity(), tf1)
    return md


def test_minkowski_diff() -> None:
    """Swept radii, normalisation flag and support points in the frame of shape0."""
    md = box_sphere(2.0)
    assert md.swept_sphere_radius == [0.0, 0.5]
    assert not md.normalize_support_direction
    md.normalize_support_direction = True
    assert md.normalize_support_direction
    assert md.support0([1.0, 1.0, 1.0], 0) == pytest.approx([0.5, 0.5, 0.5], abs=1e-9)
    assert md.support1([-1.0, 0.0, 0.0], 0) == [2.0, 0.1, 0.0]
    swept = md.support1([-1.0, 0.0, 0.0], 0, compute_swept_sphere_support=True)
    assert swept == pytest.approx([1.5, 0.1, 0.0])
    s0, s1, hint = md.support(X)
    assert s0[0] == pytest.approx(0.5)
    assert s1 == [2.0, 0.1, 0.0]
    assert hint == [0, 0]
    with pytest.raises(RuntimeError, match="Unsupported"):
        md.set(rucoal.Halfspace(), rucoal.Box())
    with pytest.raises(RuntimeError, match="set"):
        rucoal.MinkowskiDiff().support(X)


def test_gjk() -> None:
    """Evaluate, its results, early break, settings and reset."""
    md = box_sphere(2.0)
    gjk = rucoal.GJK(MAX_ITERATIONS, TOLERANCE)
    assert gjk.getNumMaxIterations() == MAX_ITERATIONS
    assert gjk.getTolerance() == TOLERANCE
    assert gjk.evaluate(md, X) == rucoal.GJKStatus.NoCollision
    assert gjk.distance == pytest.approx(1.0)
    assert gjk.ray == pytest.approx(RAY)
    assert gjk.getNumIterations() == ITERATIONS
    assert gjk.getNumIterationsMomentumStopped() == 0
    assert gjk.hasClosestPoints()
    assert gjk.getGuessFromSimplex() == pytest.approx(RAY)
    w0, w1, n = gjk.getWitnessPointsAndNormal(md)
    assert w0 == pytest.approx([0.5, 0.1, 0.0])
    assert w1 == pytest.approx([1.5, 0.1, 0.0])
    assert n == pytest.approx(X)
    gjk.setDistanceEarlyBreak(0.1)
    assert gjk.evaluate(md, X, [0, 0]) == rucoal.GJKStatus.NoCollisionEarlyStopped
    assert gjk.distance == pytest.approx(EARLY_BREAK_DISTANCE_M, abs=1e-12)
    gjk.gjk_variant = rucoal.GJKVariant.NesterovAcceleration
    gjk.convergence_criterion = rucoal.GJKConvergenceCriterion.DualityGap
    gjk.convergence_criterion_type = rucoal.GJKConvergenceCriterionType.Absolute
    gjk.reset(64, 1e-8)
    assert gjk.gjk_variant == rucoal.GJKVariant.NesterovAcceleration
    assert gjk.evaluate(box_sphere(0.3), X) == rucoal.GJKStatus.Collision
    assert len(gjk.support_hint) == len([0, 0])
    with pytest.raises(RuntimeError, match="tolerance"):
        rucoal.GJK(8, 0.0)


def test_gjk_status() -> None:
    """GJKStatus values follow the declaration order."""
    statuses = [rucoal.GJKStatus.DidNotRun, rucoal.GJKStatus.Collision]
    assert [int(s) for s in statuses] == [0, 5]
