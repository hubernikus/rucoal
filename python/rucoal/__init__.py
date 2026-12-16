"""Collision detection and distance computation library."""

import copyreg
from typing import NoReturn

from rucoal import _rucoal

# Re-export every binding so a new one needs no edit here, only in the stub.
from rucoal._rucoal import *  # noqa: F403


class _RuntimeTypeError(RuntimeError, TypeError):
    """Pickling or instantiating a class that does not support it.

    A RuntimeError, as the C++ bindings raise, and a TypeError, as Python raises by default.
    """


def _not_picklable(obj: object) -> NoReturn:
    msg = f'Pickling of "rucoal.{type(obj).__name__}" instances is not enabled'
    raise _RuntimeTypeError(msg)


def _reduce_enum(member: object) -> tuple[object, tuple[type, str]]:
    """Pickle an enum member by name, so it unpickles to the member itself."""
    cls = type(member)
    name = next(k for k, v in vars(cls).items() if type(v) is cls and v == member)
    return getattr, (cls, name)


# Enums are told apart by __int__.
for _cls in vars(_rucoal).values():
    if isinstance(_cls, type) and _cls.__reduce__ is object.__reduce__:
        copyreg.pickle(_cls, _reduce_enum if "__int__" in vars(_cls) else _not_picklable)
