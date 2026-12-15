"""Tests of the Python bindings."""

import pytest

from rucoal import sphere_sphere_distance


def test_separated_spheres() -> None:
    """Gap between surfaces is centre distance minus both radii."""
    assert sphere_sphere_distance((0.0, 0.0, 0.0), 0.5, (2.0, 0.0, 0.0), 0.5) == pytest.approx(1.0)


def test_overlapping_spheres_are_negative() -> None:
    """Overlap is reported as negative penetration depth."""
    assert sphere_sphere_distance([0.0, 0.0, 0.0], 1.0, [0.0, 0.0, 1.5], 1.0) == pytest.approx(-0.5)
