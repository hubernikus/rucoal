"""RUst COllision Avoidance Library (RUCOAL): collision detection and distance computation."""

import copyreg
from typing import NoReturn, SupportsInt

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


def _reduce_enum(member: SupportsInt) -> tuple[object, tuple[object, ...]]:
    """Pickle an enum member by name, so it unpickles to the member itself.

    A flag value without a name, such as a union of flags, pickles by its integer.
    """
    cls = type(member)
    name = getattr(member, "name", None)
    return (getattr, (cls, name)) if name is not None else (cls, (int(member),))


# Enums are told apart by __int__. Each gets the reference's `names` and `values` maps.
for _cls in vars(_rucoal).values():
    if isinstance(_cls, type) and _cls.__reduce__ is object.__reduce__:
        _is_enum = "__int__" in vars(_cls)
        copyreg.pickle(_cls, _reduce_enum if _is_enum else _not_picklable)
        if _is_enum:
            _members = {k: v for k, v in vars(_cls).items() if type(v) is _cls}
            _cls.names = _members
            _cls.values = {int(v): v for v in _members.values()}
