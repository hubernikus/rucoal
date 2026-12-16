"""Enum behaviour of rucoal beyond the reference's, which the parity tests cannot compare."""

import pickle

import pytest

import rucoal

# CONTACT | NO_REQUEST, a flag value without a name.
UNION = 0x1001


def test_construct_named_member() -> None:
    """An integer of a named member gives that member, with its name."""
    assert rucoal.GJKVariant(1).name == "PolyakAcceleration"
    assert rucoal.CollisionRequestFlag(2).name == "DISTANCE_LOWER_BOUND"


def test_unknown_value_raises() -> None:
    """An enum holds only its named values; a flag holds any integer but has no name then."""
    with pytest.raises(ValueError, match="7 is not a valid GJKVariant"):
        rucoal.GJKVariant(7)
    flag = rucoal.CollisionRequestFlag(3)
    with pytest.raises(AttributeError, match="has no name"):
        _ = flag.name


@pytest.mark.parametrize("protocol", range(pickle.HIGHEST_PROTOCOL + 1))
def test_pickle_keeps_members(protocol: int) -> None:
    """Named members unpickle to themselves, flag unions to an equal flag."""
    for member in rucoal.CollisionRequestFlag.names.values():
        assert pickle.loads(pickle.dumps(member, protocol)) is member  # noqa: S301 -- data pickled here
    union = rucoal.CollisionRequestFlag(UNION)
    back = pickle.loads(pickle.dumps(union, protocol))  # noqa: S301 -- data pickled here
    assert type(back) is rucoal.CollisionRequestFlag
    assert int(back) == UNION


def test_star_import_holds_no_helpers() -> None:
    """`from rucoal import *` brings the API, not the modules and types the package uses."""
    names: dict[str, object] = {}
    exec("from rucoal import *", names)  # noqa: S102 -- a star import needs a fresh namespace
    assert "GJKVariant" in names
    assert "CONTACT" in names
    assert {"copyreg", "enum", "Any", "ClassVar", "NoReturn", "Self"}.isdisjoint(names)
