"""Methods that return the object they change, as references to it in the reference."""

from types import ModuleType

import numpy as np
from _parity import REF, Obj, close

EXACT = 0.0
LO, HI = np.array([0.0, 0.0, 0.0]), np.array([1.0, 2.0, 3.0])


def expand_args(m: ModuleType) -> list[tuple[object, ...]]:
    """Arguments of every AABB.expand overload."""
    return [(0.5,), (np.array([0.1, 0.2, 0.3]),), (m.AABB(LO, HI / 2), 1.5)]


def test_aabb_expand_returns_the_box(impl: ModuleType) -> None:
    """The returned box is the box: changing it changes the original, in every overload."""
    for got_args, ref_args in zip(expand_args(impl), expand_args(REF), strict=True):
        got, ref = impl.AABB(LO, HI), REF.AABB(LO, HI)
        got.expand(*got_args).expand(1.0)
        ref.expand(*ref_args).expand(1.0)
        close(ref.min_, got.min_, EXACT, "min_")
        close(ref.max_, got.max_, EXACT, "max_")


def test_inverse_in_place_returns_the_transform(impl: ModuleType) -> None:
    """The returned transform is the transform: changing it changes the original."""

    def run(m: ModuleType) -> Obj:
        tf = m.Transform3s(np.eye(3), np.array([1.0, 2.0, 3.0]))
        tf.inverseInPlace().setTranslation(np.array([4.0, 5.0, 6.0]))
        return tf

    close(run(REF).getTranslation(), run(impl).getTranslation(), EXACT, "translation")
