"""AABB binding: constructors, queries, merging and moves."""

import math

import pytest

import rucoal


def test_constructors_and_measures() -> None:
    """Corner order does not matter; size is the volume, as in the Python API."""
    a = rucoal.AABB([1, 2, 3], [0, 0, 0])
    assert (a.min_, a.max_) == ([0, 0, 0], [1, 2, 3])
    assert (a.width(), a.height(), a.depth(), a.volume(), a.size()) == (1, 2, 3, 6, 6)
    assert a.center() == [0.5, 1, 1.5]
    assert rucoal.AABB([1, 1, 1]).min_ == [1, 1, 1]
    assert rucoal.AABB([0, 0, 0], [1, 0, 0], [0, 0, 2]).max_ == [1, 0, 2]
    assert rucoal.AABB(a) == a
    assert rucoal.AABB(a, [1, 1, 1]).min_ == [-1, -1, -1]
    empty = rucoal.AABB()
    assert empty.min_[0] > empty.max_[0]
    a.min_ = [-1, 0, 0]
    assert a.min_ == [-1, 0, 0]


def test_queries() -> None:
    """Overlap with its intersection, containment and gap distance."""
    a, b = rucoal.AABB([0, 0, 0], [2, 2, 2]), rucoal.AABB([1, 1, 1], [3, 3, 3])
    part = rucoal.AABB()
    assert a.overlap(b, part)
    assert (part.min_, part.max_) == ([1, 1, 1], [2, 2, 2])
    assert a.contain([1, 1, 1])
    assert not a.contain(b)
    far = rucoal.AABB([5, 2, 2], [6, 3, 3])
    assert not a.overlap(far)
    assert a.distance(far) == pytest.approx(3)


def test_merge_expand_and_moves() -> None:
    """Merging, in-place growth and the translate and rotate functions."""
    a, b = rucoal.AABB([0, 0, 0], [1, 1, 1]), rucoal.AABB([2, 2, 2], [3, 3, 3])
    m = a + b
    assert (m.min_, m.max_) == ([0, 0, 0], [3, 3, 3])
    a += [4, 0, 0]
    assert a.max_ == [4, 1, 1]
    assert a.expand(0.5) is a
    assert a.min_ == [-0.5, -0.5, -0.5]
    assert rucoal.translate(b, [1, 0, 0]).min_ == [3, 2, 2]
    c, s = math.cos(math.pi / 2), math.sin(math.pi / 2)
    r = rucoal.rotate(rucoal.AABB([1, 0, 0], [2, 1, 1]), [[c, -s, 0], [s, c, 0], [0, 0, 1]])
    assert r.min_ == pytest.approx([-1, 1, 0])
    assert r.max_ == pytest.approx([0, 2, 1])


def test_overlap_into_itself() -> None:
    """The intersection can be written into one of the boxes."""
    a, b = rucoal.AABB([0, 0, 0], [2, 2, 2]), rucoal.AABB([1, 1, 1], [3, 3, 3])
    assert a.overlap(b, a)
    assert (a.min_, a.max_) == ([1, 1, 1], [2, 2, 2])


def test_expand_returns_self() -> None:
    """Every expand overload returns the box itself, so calls chain on it."""
    a = rucoal.AABB([0, 0, 0], [1, 1, 1])
    assert a.expand(0.5) is a
    assert a.expand([0.1, 0.2, 0.3]) is a
    assert a.expand(rucoal.AABB([0, 0, 0], [1, 1, 1]), 2.0) is a
    tf = rucoal.Transform3s()
    assert tf.inverseInPlace() is tf
