"""Write the crates.io and PyPI READMEs from the root README.md.

Each variant drops the blocks between `<!-- <tag> -->` and `<!-- /<tag> -->` marker lines
of the tags it excludes and keeps the content of the other blocks.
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
MARKER = re.compile(r"<!--\s*(/?)\s*([\w -]*[-_ ]only)\s*-->", re.IGNORECASE)
SNIPPET = re.compile(r"<!-- --8<-- \[(start|end):[\w-]+\] -->")


def variant(text: str, drop: set[str]) -> str:
    """Return `text` without the blocks tagged in `drop` and without marker lines."""
    out: list[str] = []
    open_tag = None
    for number, line in enumerate(text.splitlines(keepends=True), 1):
        marker = MARKER.search(line)
        if marker:
            closing, tag = marker[1] == "/", marker[2]
            if tag not in TAGS or marker[0] != line.strip():
                msg = f"README.md:{number}: unknown or inline marker {line.strip()}"
                raise ValueError(msg)
            if closing != (open_tag == tag) or (not closing and open_tag):
                msg = f"README.md:{number}: unbalanced or nested marker {line.strip()}"
                raise ValueError(msg)
            open_tag = None if closing else tag
            continue
        if open_tag not in drop and not SNIPPET.fullmatch(line.strip()):
            out.append(line)
    if open_tag:
        msg = f"README.md: unclosed marker <!-- {open_tag} -->"
        raise ValueError(msg)
    return HEADER + re.sub(r"\n{3,}", "\n\n", "".join(out)).strip("\n") + "\n"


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
