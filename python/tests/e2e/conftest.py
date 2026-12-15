"""Run every parity test against rucoal, skipping until rucoal has what the test needs.

rucoal signals an unported feature by a missing name or by raising NotImplementedError.
Either one skips the test with the missing name in the reason; any other failure fails.
RUCOAL_E2E_IMPL=coal makes the implementation under test coal itself (coal-vs-coal),
so reviewers can check that every test really runs and passes.
"""

import importlib
import os
import re
from collections.abc import Generator
from types import ModuleType

import pytest
from _parity import REF

IMPL_NAME = os.environ.get("RUCOAL_E2E_IMPL", "rucoal")
IMPL = importlib.import_module(IMPL_NAME)
MISSING_ATTRIBUTE = re.compile(r"'(\w+)' object has no attribute '(\w+)'")


@pytest.fixture
def impl() -> ModuleType:
    """Return the module under test: rucoal, or coal for a coal-vs-coal run."""
    return IMPL


def missing_name(error: AttributeError) -> str | None:
    """Name coal has but rucoal lacks, or None if the error is something else."""
    obj, name = getattr(error, "obj", None), error.name
    if obj is IMPL:
        return name if name is not None and hasattr(REF, name) else None
    if obj is not None and name is not None:
        owner = obj.__name__ if isinstance(obj, type) else type(obj).__name__
    else:
        match = MISSING_ATTRIBUTE.search(str(error))
        if match is None:
            return None
        owner, name = match.groups()
    if type(obj).__module__.startswith("coal") or not hasattr(getattr(REF, owner, None), name):
        return None
    return f"{owner}.{name}"


@pytest.hookimpl(wrapper=True)
def pytest_pyfunc_call(pyfuncitem: pytest.Function) -> Generator[None, object, object]:  # noqa: ARG001 -- pytest passes hook arguments by name
    """Turn a missing rucoal feature into a skip that names it."""
    try:
        return (yield)
    except AttributeError as error:
        name = missing_name(error) if IMPL is not REF else None
        if name is None:
            raise
        pytest.skip(f"rucoal lacks {name}")
    except NotImplementedError as error:
        if IMPL is REF:
            raise
        pytest.skip(f"rucoal does not implement {error}")
