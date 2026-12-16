# Contributing

Development runs in a Docker container built from `Dockerfile`:

```sh
./dev.sh                      # shell in the container
./dev.sh make ci              # lint and test, Rust and Python
PYTHON=0 ./dev.sh make test   # Rust only
```

## Docs and media

The animations are rendered from `docs/render/render.py`,
never committed:
releases attach them as assets and the site build renders them.

```sh
./dev.sh make media                         # render docs/media and check it
./dev.sh make docs                          # build the site into site/
RUCOAL_PORT=8000 ./dev.sh make docs-serve   # live preview on http://localhost:8000
```

The first run installs the pinned tools of `docs/requirements.txt`
into a venv on the cache volume; later runs work offline.
Each animation is rendered once per page background it is shown on,
`<scene>-<page>.gif`,
so it blends into that page:
`light` for GitHub, crates.io and the docs in light mode,
`github-dark`, `crates-dark` and `docs-dark` for their dark modes,
and `pypi`, which has no dark mode.
The colours and their sources are in `PAGES` in `render.py`.
`make media` fails if an animation is missing, unused, too large, blank,
drawn past its border or off the page colour there, differs between two renders,
or jumps where it loops.

## READMEs

`README.md` is the only README to edit.
`make readmes` writes the crates.io README `crates/rucoal/README.md`
and the PyPI README `python/README.md` from it;
`make lint` fails when they are stale.
Blocks between `<!-- rust-only -->` and `<!-- /rust-only -->` reach only the crates.io README,
blocks between `<!-- python-only -->` and `<!-- /python-only -->` only the PyPI README,
and blocks between `<!-- repo-only -->` and `<!-- /repo-only -->` neither;
GitHub shows them all.
A block between `<!-- rust-only` and `/rust-only -->`,
or the same with `python-only`,
is a comment that GitHub hides:
it holds what only the crates.io or PyPI page shows,
such as the animations on that page's background.
