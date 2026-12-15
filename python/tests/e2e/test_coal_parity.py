"""rucoal must reproduce coal's results on the same inputs."""

import coal  # ty: ignore[import-not-found] -- cmeel installs coal via a .pth path ty does not follow
import numpy as np
import pytest

from rucoal import sphere_sphere_distance

TOLERANCE_M = 1e-12
CASES = 1000


def coal_sphere_distance(c1: np.ndarray, r1: float, c2: np.ndarray, r2: float) -> float:
    """Distance between two spheres computed by coal."""
    return coal.distance(
        coal.Sphere(r1),
        coal.Transform3s(np.eye(3), c1),
        coal.Sphere(r2),
        coal.Transform3s(np.eye(3), c2),
        coal.DistanceRequest(),
        coal.DistanceResult(),
    )


@pytest.mark.parametrize("seed", range(5))
def test_sphere_sphere_matches_coal(seed: int) -> None:
    """Separated and overlapping spheres give coal's signed distance."""
    rng = np.random.default_rng(seed)
    for _ in range(CASES):
        c1, c2 = rng.uniform(-1.0, 1.0, (2, 3))
        r1, r2 = rng.uniform(0.01, 0.8, 2)
        expected = coal_sphere_distance(c1, r1, c2, r2)
        actual = sphere_sphere_distance(c1.tolist(), r1, c2.tolist(), r2)
        assert actual == pytest.approx(expected, abs=TOLERANCE_M)
