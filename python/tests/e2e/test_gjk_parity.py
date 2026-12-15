"""GJK and MinkowskiDiff, driven directly from Python, match coal."""

from types import ModuleType

import numpy as np
import pytest
from _parity import (
    REF,
    SHAPES,
    UNBOUNDED,
    Obj,
    close,
    point_tol,
    random_rotation,
    transform,
    unit,
)

GJK_SHAPES = [n for n in SHAPES if n not in UNBOUNDED]
PAIRS = [(a, b) for i, a in enumerate(GJK_SHAPES) for b in GJK_SHAPES[i:]]
VARIANTS = ["DefaultGJK", "PolyakAcceleration", "NesterovAcceleration"]
CRITERIA = [("Default", "Relative"), ("DualityGap", "Absolute"), ("Hybrid", "Relative")]
# Centre distances along one direction: separated, near contact and overlapping.
OFFSETS_M = [2.0, 0.9, 0.6, 0.2]
TOL = 1e-6
# coal fixes its box inflation once per process, from the first box support direction:
# 1 + 1e-10 if it has a zero component, else 1. rucoal always uses 1 + 1e-10. The
# inflation shifts supports by 1e-10 m, enough to flip near-tied support hints, so
# make coal's first box query one with zero components, as GJK's default guess is.


def prime_box_inflation() -> bool:
    """Fix coal's box inflation with GJK's default first direction; True if inflated.

    GJK from guess x finds boxes of side 2 m, 3 m apart, at 1 m minus the inflation.
    """
    box, tf0, tf1 = REF.Box(2.0, 2.0, 2.0), REF.Transform3s(), REF.Transform3s()
    tf1.setTranslation(np.array([3.0, 0.0, 0.0]))
    md = REF.MinkowskiDiff()
    md.set(box, box, tf0, tf1, False)  # noqa: FBT003 -- coal takes the flag only by position
    gjk = REF.GJK(128, TOL)
    gjk.evaluate(md, np.array([1.0, 0.0, 0.0]), np.array([0, 0], dtype=np.int32))
    return gjk.distance < 1.0


COAL_BOX_INFLATED = prime_box_inflation()


def run_gjk(m: ModuleType, names: tuple[str, str], offset_m: float, settings: Obj) -> Obj:
    """Status, distance, ray, iterations and hints of one GJK.evaluate of module m."""
    variant, (criterion, kind), early_break = settings
    rng = np.random.default_rng(7)
    s0, s1 = (SHAPES[n](m) for n in names)
    r0, t0 = random_rotation(rng), rng.normal(size=3)
    r1, direction = random_rotation(rng), unit(rng.normal(size=3))
    tf0, tf1 = transform(m, r0, t0), transform(m, r1, t0 + offset_m * direction)
    md = m.MinkowskiDiff()
    md.set(s0, s1, tf0, tf1, False)  # noqa: FBT003 -- coal takes the flag only by position
    gjk = m.GJK(128, TOL)
    gjk.gjk_variant = getattr(m.GJKVariant, variant)
    gjk.convergence_criterion = getattr(m.GJKConvergenceCriterion, criterion)
    gjk.convergence_criterion_type = getattr(m.GJKConvergenceCriterionType, kind)
    if early_break is not None:
        gjk.setDistanceEarlyBreak(early_break)
    status = gjk.evaluate(md, np.array([1.0, 0.0, 0.0]), np.array([0, 0], dtype=np.int32))
    return (
        int(status),
        gjk.distance,
        gjk.ray,
        gjk.getNumIterations(),
        gjk.getNumIterationsMomentumStopped(),
        np.asarray(gjk.support_hint),
        gjk.hasClosestPoints(),
        md.normalize_support_direction,
    )


def compare(impl: ModuleType, names: tuple[str, str], settings: Obj) -> None:
    """Every GJK output of a pair at every offset."""
    assert COAL_BOX_INFLATED, "an earlier test fixed coal's box inflation to 1"
    for offset in OFFSETS_M:
        ref, got = run_gjk(REF, names, offset, settings), run_gjk(impl, names, offset, settings)
        what = f"{names} {offset} m {settings}"
        assert got[0] == ref[0], f"{what} status"
        assert got[6:] == ref[6:], f"{what} closest points, normalisation"
        if settings[0] == "NesterovAcceleration":
            # Nesterov's slow final steps amplify rounding: perturbing coal's offset by
            # 1 ulp moves its own ray by 1e-7 m and its iteration count by 3.
            close(ref[1], got[1], TOL, f"{what} distance")
            close(ref[2], got[2], point_tol(TOL), f"{what} ray")
            continue
        close(ref[1], got[1], 1e-9, f"{what} distance")
        close(ref[2], got[2], 1e-9, f"{what} ray")
        assert got[3:5] == ref[3:5], f"{what} iterations"
        np.testing.assert_array_equal(got[5], ref[5], err_msg=f"{what} hints")


@pytest.mark.parametrize("names", PAIRS, ids="-".join)
@pytest.mark.parametrize("variant", VARIANTS)
def test_gjk_evaluate(impl: ModuleType, names: tuple[str, str], variant: str) -> None:
    """Each pair with each variant, cycling the convergence criteria."""
    criterion = CRITERIA[VARIANTS.index(variant)]
    compare(impl, names, (variant, criterion, None))


@pytest.mark.parametrize("names", [("Box", "Sphere"), ("Capsule", "Ellipsoid")], ids="-".join)
def test_gjk_early_break(impl: ModuleType, names: tuple[str, str]) -> None:
    """A distance upper bound stops GJK early once a separating plane beats it."""
    compare(impl, names, ("DefaultGJK", CRITERIA[0], 0.1))


@pytest.mark.parametrize("name", UNBOUNDED)
def test_minkowski_diff_rejects_unbounded(impl: ModuleType, name: str) -> None:
    """GJK has no support for unbounded shapes."""
    md = impl.MinkowskiDiff()
    with pytest.raises(RuntimeError, match="Unsupported geometric shape"):
        md.set(SHAPES[name](impl), SHAPES["Box"](impl), False)  # noqa: FBT003 -- as above


def test_gjk_status_names(impl: ModuleType) -> None:
    """GJKStatus values and names."""
    for name, value in REF.GJKStatus.names.items():
        assert int(getattr(impl.GJKStatus, name)) == int(value), name
