"""Every case of bench/compare.py builds and runs through both Python APIs."""

import importlib.util
from pathlib import Path

import coal  # ty: ignore[import-not-found] -- cmeel installs the reference module via a .pth path ty does not follow
import pytest

import rucoal

_spec = importlib.util.spec_from_file_location(
    "compare", Path(__file__).parents[2] / "bench" / "compare.py"
)
assert _spec is not None
assert _spec.loader is not None
compare = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(compare)
CASES = compare.cases()


@pytest.mark.parametrize("name", list(CASES))
def test_case_runs_on_both(name: str) -> None:
    """The case builds its scene and runs one call through each implementation."""
    for m in (coal, rucoal):
        CASES[name](m)()
