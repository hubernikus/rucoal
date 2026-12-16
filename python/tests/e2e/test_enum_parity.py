"""Enums act as the integers they stand for, with the reference's names, maps and operators."""

import json
import math
import operator
import pickle
from collections.abc import Callable
from types import ModuleType

import numpy as np
import pytest
from _parity import REF, Obj

ENUMS = [
    "OBJECT_TYPE",
    "NODE_TYPE",
    "GJKInitialGuess",
    "GJKVariant",
    "GJKConvergenceCriterion",
    "GJKConvergenceCriterionType",
    "CollisionRequestFlag",
    "GJKStatus",
    "BVHModelType",
    "BVHBuildState",
    "ContactPatchDirection",
]
BINARY = [
    operator.add,
    operator.sub,
    operator.mul,
    operator.truediv,
    operator.floordiv,
    operator.mod,
    divmod,
    operator.pow,
    operator.lshift,
    operator.rshift,
    operator.and_,
    operator.xor,
    operator.or_,
    operator.lt,
    operator.le,
    operator.eq,
    operator.ne,
    operator.gt,
    operator.ge,
]
UNARY: list[Callable[[Obj], object]] = [
    int,
    float,
    bool,
    hash,
    str,
    operator.index,
    operator.neg,
    operator.pos,
    operator.abs,
    operator.invert,
    round,
    math.trunc,
    math.floor,
    math.ceil,
    lambda v: round(v, -1),
    lambda v: v.name,
    lambda v: f"{v}|{v:d}|{v:>6}|{v:x}",
    lambda v: f"{'%d' % v}",  # noqa: UP031 -- printf-style formatting is what is tested
    lambda v: [10, 20, 30, 40, 50, 60][v % 6],
]
# Integers and bool values that bool arguments take, as the reference's do.
BOOL_ARGUMENTS = [True, False, 3, 0, -1, 2**70, None]
# CONTACT | DISTANCE_LOWER_BOUND.
UNION = 3
MAX_CONTACTS = 4
NEAREST_POINTS_DEPRECATED = "enable_nearest_points has been marked as deprecated"
BOOL_FIELDS = [
    ("CollisionRequest", "enable_contact"),
    ("CollisionRequest", "enable_timings"),
    ("DistanceRequest", "enable_signed_distance"),
]


class Index:
    """Not an integer, but convertible to one."""

    def __index__(self) -> int:
        """Return 1."""
        return 1


def repr_of(value: Obj) -> str:
    """Repr without the module path, which differs between the packages."""
    return repr(value).removeprefix(f"{type(value).__module__}.")


def members(m: ModuleType, name: str) -> list[tuple[str, Obj]]:
    """Named members of enum `name` of module `m`, ordered by name."""
    return sorted(getattr(m, name).names.items())


def outcome(f: Callable[[], object]) -> object:
    """Return f(), or the class of the error it raises."""
    try:
        return f()
    except (TypeError, ValueError, ArithmeticError) as error:
        return type(error)


@pytest.mark.parametrize("name", ENUMS)
def test_names_and_values(impl: ModuleType, name: str) -> None:
    """`names` and `values` map to the class's own members, as in the reference."""
    cls = getattr(impl, name)
    assert [(k, int(v)) for k, v in members(impl, name)] == [
        (k, int(v)) for k, v in members(REF, name)
    ]
    assert sorted(cls.values) == sorted(getattr(REF, name).values)
    for key, member in cls.names.items():
        assert member is getattr(cls, key)
        assert cls.values[int(member)] is member
        assert member.names is cls.names


@pytest.mark.parametrize("name", ENUMS)
def test_unary(impl: ModuleType, name: str) -> None:
    """Conversions, name, str, repr, format and unary operators match the reference."""
    for (key, got), (_, ref) in zip(members(impl, name), members(REF, name), strict=True):
        assert repr_of(got) == repr_of(ref) == f"{name}.{key}"
        for f in UNARY:
            assert outcome(lambda f=f, v=got: f(v)) == outcome(lambda f=f, v=ref: f(v)), (key, f)


@pytest.mark.parametrize("name", ENUMS)
def test_binary(impl: ModuleType, name: str) -> None:
    """Operators with integers, floats and members give the reference's plain results."""
    pairs = list(zip(members(impl, name), members(REF, name), strict=True))
    for (_, got), (_, ref) in pairs:
        for f in BINARY:
            for other in [3, -2, 0, 1.5]:
                expected = outcome(lambda f=f, a=ref, b=other: f(a, b))
                assert outcome(lambda f=f, a=got, b=other: f(a, b)) == expected
                expected = outcome(lambda f=f, a=ref, b=other: f(b, a))
                assert outcome(lambda f=f, a=got, b=other: f(b, a)) == expected
            for (_, got_other), (_, ref_other) in pairs:
                expected = outcome(lambda f=f, a=ref, b=ref_other: f(a, b))
                assert outcome(lambda f=f, a=got, b=got_other: f(a, b)) == expected
    for (_, got), (_, ref) in pairs:
        assert type(got | got) is type(ref | ref) is int
        assert pow(got, 3, 5) == pow(ref, 3, 5)


@pytest.mark.parametrize("name", ENUMS)
def test_construct_from_int(impl: ModuleType, name: str) -> None:
    """The class called with a member's integer gives an equal member, and with no value 0."""
    for _, member in members(impl, name):
        back = getattr(impl, name)(int(member))
        assert type(back) is type(member)
        assert back == member
    if 0 in getattr(impl, name).values:
        assert getattr(impl, name)() == 0


def test_hash_matches_int(impl: ModuleType) -> None:
    """Members hash as their integers, so they and integers share dict keys."""
    flags = impl.CollisionRequestFlag
    table = {flags.CONTACT: "contact", 2: "lower bound"}
    assert table[1] == "contact"
    assert table[flags.DISTANCE_LOWER_BOUND] == "lower bound"


def test_flag_union(impl: ModuleType) -> None:
    """A union of flags is an int; as a CollisionRequestFlag it sets every flag it holds."""
    flags, ref_flags = impl.CollisionRequestFlag, REF.CollisionRequestFlag
    union = flags.CONTACT | flags.DISTANCE_LOWER_BOUND
    assert union == ref_flags.CONTACT | ref_flags.DISTANCE_LOWER_BOUND == UNION
    flag = flags(union)
    assert int(flag) == UNION
    assert repr_of(flag) == repr_of(ref_flags(3)) == "CollisionRequestFlag(3)"
    assert str(flag) == repr(flag)
    for value in [union, flags.CONTACT | 0, flags.NO_REQUEST | flags.CONTACT]:
        got = impl.CollisionRequest(flags(value), MAX_CONTACTS)
        ref = REF.CollisionRequest(ref_flags(value), MAX_CONTACTS)
        assert got.enable_contact == ref.enable_contact
        assert got.num_max_contacts == ref.num_max_contacts == MAX_CONTACTS
    back = pickle.loads(pickle.dumps(flag))  # noqa: S301 -- data pickled here
    assert type(back) is flags
    assert back == UNION


@pytest.mark.parametrize(("cls", "field"), BOOL_FIELDS)
def test_bool_fields_take_ints(impl: ModuleType, cls: str, field: str) -> None:
    """Bool fields take integers, enum members, flag unions and None, as in the reference."""
    flags, ref_flags = impl.CollisionRequestFlag, REF.CollisionRequestFlag
    arguments = [
        *((v, v) for v in BOOL_ARGUMENTS),
        (flags.CONTACT, ref_flags.CONTACT),
        (
            flags.CONTACT | flags.DISTANCE_LOWER_BOUND,
            ref_flags.CONTACT | ref_flags.DISTANCE_LOWER_BOUND,
        ),
        (impl.GJKVariant.DefaultGJK, REF.GJKVariant.DefaultGJK),
    ]
    for got_value, ref_value in arguments:
        got, ref = getattr(impl, cls)(), getattr(REF, cls)()
        setattr(got, field, got_value)
        setattr(ref, field, ref_value)
        assert getattr(got, field) is getattr(ref, field), (field, got_value)
    for wrong in [1.0, "yes", np.True_, np.int64(1), Index()]:
        for m in (impl, REF):
            with pytest.raises(TypeError):
                setattr(getattr(m, cls)(), field, wrong)


@pytest.mark.parametrize("value", BOOL_ARGUMENTS)
def test_distance_request_takes_int(impl: ModuleType, value: object) -> None:
    """DistanceRequest's bool argument takes integers and None, as in the reference."""
    with pytest.warns(DeprecationWarning, match=NEAREST_POINTS_DEPRECATED):
        got = impl.DistanceRequest(value).enable_nearest_points
    with pytest.warns(DeprecationWarning, match=NEAREST_POINTS_DEPRECATED):
        ref = REF.DistanceRequest(value).enable_nearest_points
    assert got is ref


@pytest.mark.parametrize(
    ("cls", "names"),
    [
        ("CollisionRequestFlag", ["CONTACT", "DISTANCE_LOWER_BOUND", "NO_REQUEST"]),
        ("ContactPatchDirection", ["DEFAULT", "INVERTED"]),
    ],
)
def test_module_attributes_are_members(impl: ModuleType, cls: str, names: list[str]) -> None:
    """The module-level enum values are the class's members themselves."""
    for name in names:
        assert getattr(impl, name) is getattr(getattr(impl, cls), name)


@pytest.mark.parametrize("value", [-(2**31), 2**31 - 1])
def test_flag_extremes(impl: ModuleType, value: int) -> None:
    """Unary operators on the 32-bit extremes of a flag give the reference's integers."""
    got, ref = impl.CollisionRequestFlag(value), REF.CollisionRequestFlag(value)
    for f in [int, float, hash, operator.neg, operator.pos, operator.abs, operator.invert]:
        assert f(got) == f(ref), f


@pytest.mark.parametrize("name", ENUMS)
def test_members_are_ints(impl: ModuleType, name: str) -> None:
    """Members are int instances, so int-only uses such as json and bit_length work."""
    for (_, got), (_, ref) in zip(members(impl, name), members(REF, name), strict=True):
        assert isinstance(got, int)
        assert isinstance(ref, int)
        assert json.dumps(got) == json.dumps(ref)
        assert got.bit_length() == ref.bit_length()
        assert got.to_bytes(4, "little", signed=True) == ref.to_bytes(4, "little", signed=True)


def test_returned_enums_are_members(impl: ModuleType) -> None:
    """Enum attributes and return values are the class members themselves."""
    request = impl.CollisionRequest()
    assert request.gjk_variant is impl.GJKVariant.DefaultGJK
    request.gjk_variant = impl.GJKVariant.NesterovAcceleration
    assert request.gjk_variant is impl.GJKVariant.NesterovAcceleration
    assert impl.Box(1.0, 1.0, 1.0).getNodeType() is impl.NODE_TYPE.GEOM_BOX
    assert impl.Box(1.0, 1.0, 1.0).getObjectType() is impl.OBJECT_TYPE.OT_GEOM


def test_plain_int_rejected_where_enum_expected(impl: ModuleType) -> None:
    """An enum argument takes only members of its class, not plain integers."""
    for value in [1, impl.CollisionRequestFlag.CONTACT]:
        with pytest.raises(TypeError):
            impl.CollisionRequest().gjk_variant = value
