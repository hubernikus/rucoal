"""Volume, centre of mass and inertia bindings of the shape classes."""

import math

import pytest

import rucoal


def test_sphere_mass_properties() -> None:
    """A sphere's closed forms, as plain lists."""
    s = rucoal.Sphere(0.5)
    v = 4 / 3 * math.pi * 0.5**3
    assert s.computeVolume() == pytest.approx(v)
    assert s.computeCOM() == [0.0, 0.0, 0.0]
    i = 0.4 * 0.25 * v
    expected = [[i, 0, 0], [0, i, 0], [0, 0, i]]
    for got, want in zip(s.computeMomentofInertia(), expected, strict=True):
        assert got == pytest.approx(want)


def test_cone_inertia_about_com() -> None:
    """The cone is the shape whose centre of mass is off the origin."""
    c = rucoal.Cone(0.35, 0.7)
    assert c.computeCOM() == [0.0, 0.0, -0.175]
    about_origin, about_com = c.computeMomentofInertia(), c.computeMomentofInertiaRelatedToCOM()
    shift = c.computeVolume() * 0.175**2
    assert about_com[0][0] == pytest.approx(about_origin[0][0] - shift)
    assert about_com[2][2] == pytest.approx(about_origin[2][2])


def test_shapes_without_volume() -> None:
    """Triangle, half-space and plane: zero volume, NaN inertia."""
    for s in (rucoal.TriangleP(), rucoal.Halfspace(), rucoal.Plane()):
        assert s.computeVolume() == 0.0
        assert s.computeCOM() == [0.0, 0.0, 0.0]
        assert all(math.isnan(x) for row in s.computeMomentofInertia() for x in row)
