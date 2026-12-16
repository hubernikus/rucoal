"""The scripts in examples/ run without error."""

import runpy
from pathlib import Path

import pytest

EXAMPLES = sorted((Path(__file__).parents[2] / "examples").glob("*.py"))


def test_examples_found() -> None:
    """The glob finds the example scripts."""
    assert EXAMPLES


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: p.stem)
def test_example_runs(path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Each example runs and prints."""
    runpy.run_path(str(path), run_name="__main__")
    assert capsys.readouterr().out
