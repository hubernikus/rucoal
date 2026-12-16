"""Write the crates.io and PyPI READMEs from the root README.md.

Each variant drops the blocks between `<!-- <tag> -->` and `<!-- /<tag> -->` marker lines
of the tags it excludes and keeps the content of the other blocks.
A block between `<!-- <tag>` and `/<tag> -->` is the same, but GitHub hides it as a comment,
so it can hold what only the crates.io or PyPI page shows; it must not contain `-->` or `--!>`.
Markers inside code fences are content.
It also drops the docs snippet markers, which only the docs site needs.
`--check` fails instead of writing when a committed variant is stale.
"""

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HEADER = "<!-- Generated from the root README.md by `make readmes`; do not edit. -->\n\n"
VARIANTS = {
    ROOT / "crates/rucoal/README.md": {"python-only", "repo-only"},
    ROOT / "python/README.md": {"rust-only", "repo-only"},
}
TAGS = {"rust-only", "python-only", "repo-only"}
# Loose on purpose: a misspelled marker must fail, not leak its block as a plain comment.
MARKER = re.compile(r"<!--\s*/?\s*[\w -]*[-_ ]only\b|[\w -]*[-_ ]only\s*-->", re.IGNORECASE)
# Groups: comment start, closing slash, tag, comment end.
MARKER_LINE = re.compile(r"(<!--)?\s*(/?)\s*([\w -]*?)\s*(-->)?")
FENCE = re.compile(r"(`{3,}|~{3,})")
# Either ends an HTML comment, so inside a hidden block it would show the rest on GitHub.
COMMENT_END = re.compile(r"--!?>")
SNIPPET = re.compile(r"<!-- --8<-- \[(start|end):[\w-]+\] -->")


def _fence(stripped: str, fence: str) -> str:
    """Return the code fence open after the line `stripped`, or "" outside code fences."""
    if fence:
        return "" if stripped.startswith(fence) and not stripped.strip(fence[0]) else fence
    opening = FENCE.match(stripped)
    return opening[1] if opening else ""


def _open_tag(line: str, number: int, open_tag: tuple[str, bool] | None) -> tuple[str, bool] | None:
    """Return the (tag, hidden) block open after the marker line `line`; raise if broken."""
    stripped = line.strip()
    marker = MARKER_LINE.fullmatch(stripped)
    start, slash, tag, end = marker.groups(default="") if marker else ("", "", "", "")
    closing, hidden = slash == "/", bool(start) != bool(end)
    # A hidden marker opens with `<!--` or closes with `/<tag> -->`; hidden everywhere is useless.
    # Indented, GitHub may take the opening line for code and show the block.
    broken = hidden and (bool(start) == closing or tag == "repo-only" or line[0].isspace())
    if tag not in TAGS or not (start or end) or broken:
        msg = f"README.md:{number}: unknown or inline marker {stripped}"
        raise ValueError(msg)
    if closing != (open_tag == (tag, hidden)) or (not closing and open_tag):
        msg = f"README.md:{number}: unbalanced or nested marker {stripped}"
        raise ValueError(msg)
    return None if closing else (tag, hidden)


def variant(text: str, drop: set[str]) -> str:
    """Return `text` without the blocks tagged in `drop` and without marker lines."""
    out: list[str] = []
    open_tag = None
    fence = ""
    removed = False
    for number, line in enumerate(text.splitlines(keepends=True), 1):
        stripped = line.strip()
        in_code = bool(fence)
        fence = _fence(stripped, fence)
        prose = not in_code and not fence
        if prose and MARKER.search(line):
            open_tag = _open_tag(line, number, open_tag)
            removed = True
        elif open_tag and open_tag[1] and COMMENT_END.search(line):
            msg = f"README.md:{number}: `-->` or `--!>` inside a block hidden on GitHub"
            raise ValueError(msg)
        elif (open_tag and open_tag[0] in drop) or (prose and SNIPPET.fullmatch(stripped)):
            removed = True
        # Only blank lines next to a removed block collapse; code keeps its own.
        elif stripped or not removed or (out and out[-1].strip()):
            out.append(line)
            removed = removed and not stripped
    if open_tag:
        msg = f"README.md: unclosed marker <!-- {open_tag[0]} -->"
        raise ValueError(msg)
    if fence:
        msg = f"README.md: unclosed code fence {fence}"
        raise ValueError(msg)
    return HEADER + "".join(out).strip("\n") + "\n"


def main() -> int:
    """Write or check every variant."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="fail if a variant is stale")
    check = parser.parse_args().check
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    stale = []
    for path, drop in VARIANTS.items():
        content = variant(text, drop)
        if path.exists() and path.read_text(encoding="utf-8") == content:
            continue
        if check:
            stale.append(str(path.relative_to(ROOT)))
        else:
            path.write_text(content, encoding="utf-8")
    if stale:
        sys.stderr.write(f"stale, run `make readmes`: {', '.join(stale)}\n")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
