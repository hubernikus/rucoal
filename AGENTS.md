# rucoal

Rust port of [coal](https://github.com/coal-library/coal).
Core crate `crates/rucoal`, Python bindings `crates/rucoal-py` (PyO3, maturin) exposed as the `rucoal` package in `python/`.

## Tests
- Running tests is always allowed: `./dev.sh make test`.
- Never change or delete an existing test without explicit permission from the user.
- This holds above all for the end-to-end tests in `python/tests/e2e/`.
- Every ported feature gets an end-to-end test comparing it with the pinned coal release.
- A failing test means the code is wrong until the user says otherwise; fix the code, not the test.
- Adding new tests needs no permission.
- Every new Rust function gets a unit test in its module or an integration test in `crates/rucoal/tests/`.
- Every new Python binding gets a test in `python/tests/` and a signature in `python/rucoal/_rucoal.pyi`.

## Environment
- Run everything in the dev container: `./dev.sh make <target>`, or `./dev.sh` for a shell.
- `PYTHON=0 ./dev.sh make <target>` skips the Python bindings.
- `Dockerfile` is the only image, used for development and CI.
- Python tools are listed in the `dev` group of `pyproject.toml`.

## Linting
- `make lint` must pass: rustfmt, clippy pedantic with `-D warnings`, rustdoc, ruff (all rules), ty.
- Fix lints instead of silencing them.
- An `#[allow]` or `# noqa` needs a comment stating why.

## Porting
- Follow `PORTING.md` for order, tracks and milestones.
- Port coal faithfully, function by function; do not redesign algorithms.
- Name the coal source a ported function comes from in its doc comment.
- Lengths are metres; make other units explicit in names (`_deg`, `_mm`).
- Verify numerics against coal itself (`pip install coal`) once a feature lands.
- When code is ported from coal, add coal's copyright lines to `LICENSE`, as BSD-3-Clause requires.

## Unsafe
- Avoid `unsafe`.
- Each remaining `unsafe` block needs a `// SAFETY:` comment and the user's confirmation before commit.
