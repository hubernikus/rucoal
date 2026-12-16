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
`make media` fails if an animation is missing, too large, blank, drawn past its border,
or differs between two renders.
