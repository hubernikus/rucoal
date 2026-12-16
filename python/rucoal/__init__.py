"""Collision detection and distance computation library."""

import copyreg
from typing import NoReturn

from rucoal import _rucoal

# Re-export every binding so a new one needs no edit here, only in the stub.
from rucoal._rucoal import *  # noqa: F403


class _NotPicklableError(RuntimeError, TypeError):
    """Pickling of a class without pickle support.

    A RuntimeError, as the C++ bindings raise, and a TypeError, as Python raises by default.
    """


def _not_picklable(obj: object) -> NoReturn:
    msg = f'Pickling of "rucoal.{type(obj).__name__}" instances is not enabled'
    raise _NotPicklableError(msg)


# Enums (with __int__) are left out: they lack pickle support but are picklable in C++.
for _cls in vars(_rucoal).values():
    if (
        isinstance(_cls, type)
        and _cls.__reduce__ is object.__reduce__
        and "__int__" not in vars(_cls)
    ):
        copyreg.pickle(_cls, _not_picklable)
