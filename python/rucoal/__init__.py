"""RUst COllision Avoidance Library (RUCOAL): collision detection and distance computation."""

import copyreg
import enum
from typing import Any, ClassVar, NoReturn, Self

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


class _EnumType(enum.EnumType):
    """Metaclass whose classes called without a value give the member of 0."""

    def __call__(cls, value: object = 0, *args: Any, **kwargs: Any) -> Any:  # noqa: ANN401 -- forwards the functional API
        return super().__call__(value, *args, **kwargs)


class _IntEnum(enum.IntEnum, metaclass=_EnumType):
    """Base of the enums: members are integers, named and printed as the reference's."""

    names: ClassVar[dict[str, Self]]
    values: ClassVar[dict[int, Self]]

    @property
    def name(self) -> str:
        """The member's name; a flag value without one raises AttributeError."""
        if self._name_ is None:
            msg = f"{int(self)} has no name"
            raise AttributeError(msg)
        return self._name_

    def __repr__(self) -> str:
        cls = type(self).__name__
        if self._name_ is None:
            return f"rucoal.{cls}({int(self)})"
        return f"rucoal.{cls}.{self._name_}"

    def __str__(self) -> str:
        return self._name_ or repr(self)

    def __format__(self, spec: str) -> str:
        return int.__format__(self, spec) if spec else str(self)


class _IntFlag(_IntEnum):
    """Base of the bit sets, which hold any integer, named or not."""

    @classmethod
    def _missing_(cls, value: object) -> Self | None:
        if not isinstance(value, int):
            return None
        member = int.__new__(cls, value)
        member._name_ = None  # ty: ignore[invalid-assignment] -- unnamed values have no name
        member._value_ = value
        return member


# Native classes without their own pickling refuse it; the enums below are not native.
for _cls in vars(_rucoal).values():
    if isinstance(_cls, type) and _cls.__reduce__ is object.__reduce__:
        copyreg.pickle(_cls, _not_picklable)

# Enums are built here from the native module's specs, as int subclasses like the
# reference's; the native module converts its values through these classes.
_specs: dict[str, Any] = _rucoal._ENUMS  # noqa: SLF001  # ty: ignore[missing-attribute] -- not in the stub
for _name, (_members, _is_flag) in _specs.items():
    _cls: Any = (_IntFlag if _is_flag else _IntEnum)(
        _name, _members, module=__name__, qualname=_name
    )
    # Each enum class has __int__ of its own, which tells the enums apart, as before.
    _cls.__int__ = int.__int__
    _cls.names = dict(_cls.__members__)
    _cls.values = {int(v): v for v in _cls.names.values()}
    _specs[_name] = _cls
    setattr(_rucoal, _name, _cls)
    globals()[_name] = _cls
# The members of these are also module attributes, kept for API compatibility.
for _member in (*_specs["CollisionRequestFlag"], *_specs["ContactPatchDirection"]):
    setattr(_rucoal, _member.name, _member)
    globals()[_member.name] = _member
# Keep the helpers above out of `from rucoal import *`.
del copyreg, enum, Any, ClassVar, NoReturn, Self
