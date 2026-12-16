"""scripts/readme_variants.py drops the other language's blocks and rejects broken markers."""

import importlib.util
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location(
    "readme_variants", Path(__file__).parents[2] / "scripts" / "readme_variants.py"
)
assert _spec is not None
assert _spec.loader is not None
readme_variants = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(readme_variants)

TEXT = """# t

<!-- rust-only -->
cargo
<!-- /rust-only -->

<!-- python-only -->
pip
<!-- /python-only -->

<!-- --8<-- [start:overview] -->
both
"""


def test_drops_tagged_blocks_and_markers() -> None:
    """A variant keeps the content of its own blocks and drops every marker line."""
    out = readme_variants.variant(TEXT, {"python-only"})
    assert out == readme_variants.HEADER + "# t\n\ncargo\n\nboth\n"


@pytest.mark.parametrize(
    "text",
    [
        "<!-- rust-only -->\n",
        "<!-- /rust-only -->\n",
        "<!-- rust-only -->\n<!-- python-only -->\n<!-- /python-only -->\n<!-- /rust-only -->\n",
    ],
)
def test_rejects_broken_markers(text: str) -> None:
    """Unclosed, unopened and nested markers fail instead of leaking a block."""
    with pytest.raises(ValueError, match="marker"):
        readme_variants.variant(text, set())


@pytest.mark.parametrize(
    "text",
    [
        "<!-- python_only -->\npip\n<!-- /python_only -->\n",
        "<!-- Python-Only -->\npip\n<!-- /Python-Only -->\n",
        "pip <!-- python-only -->\n",
    ],
)
def test_rejects_misspelled_markers(text: str) -> None:
    """A misspelled or inline marker fails instead of leaking its block."""
    with pytest.raises(ValueError, match="marker"):
        readme_variants.variant(text, {"python-only"})


def test_accepts_unspaced_markers() -> None:
    """A marker without inner spaces still drops its block."""
    text = "a\n<!--python-only-->\npip\n<!--/python-only-->\n"
    out = readme_variants.variant(text, {"python-only"})
    assert out == readme_variants.HEADER + "a\n"


def test_keeps_markers_and_blank_lines_in_code_fences() -> None:
    """Code fences pass through verbatim, blank lines and marker look-alikes included."""
    code = "```md\n<!-- python-only -->\na\n\n\n\nb\n```\n"
    out = readme_variants.variant(
        code + "<!-- python-only -->\npip\n<!-- /python-only -->\n", {"python-only"}
    )
    assert out == readme_variants.HEADER + code


HIDDEN = """a
<!-- rust-only
cargo page
/rust-only -->
<!-- python-only
pip page
/python-only -->
"""


@pytest.mark.parametrize(
    ("drop", "kept"), [({"python-only"}, "cargo page"), ({"rust-only"}, "pip page")]
)
def test_hidden_blocks_reach_their_page(drop: set[str], kept: str) -> None:
    """A block hidden on GitHub as a comment reaches its own variant without the comment."""
    assert readme_variants.variant(HIDDEN, drop) == readme_variants.HEADER + f"a\n{kept}\n"


@pytest.mark.parametrize(
    "text",
    [
        "<!-- rust-only\na\n<!-- /rust-only -->\n",
        "<!-- rust-only -->\na\n/rust-only -->\n",
        "<!-- /rust-only\n",
        "rust-only -->\n",
        "<!-- repo-only\na\n/repo-only -->\n",
        "<!-- rust-only\na --> b\n/rust-only -->\n",
    ],
)
def test_rejects_broken_hidden_blocks(text: str) -> None:
    """Mixed, reversed, everywhere-hidden or prematurely closed hidden blocks fail."""
    with pytest.raises(ValueError, match=r"marker|-->"):
        readme_variants.variant(text, set())


def test_rejects_bang_comment_end_in_hidden_block() -> None:
    """`--!>` also ends an HTML comment, so it would show the rest of a hidden block."""
    with pytest.raises(ValueError, match="--!>"):
        readme_variants.variant("<!-- rust-only\na --!> b\n/rust-only -->\n", set())


@pytest.mark.parametrize(
    "text", ["    <!-- rust-only\na\n/rust-only -->\n", "<!-- rust-only\na\n /rust-only -->\n"]
)
def test_rejects_indented_hidden_markers(text: str) -> None:
    """An indented hidden marker could render as code on GitHub and show its block."""
    with pytest.raises(ValueError, match="marker"):
        readme_variants.variant(text, set())
