# Run inside the dev container: ./dev.sh make <target>
# PYTHON=0 skips building and checking the Python bindings.
PYTHON ?= 1
NO_PY := $(if $(filter 0,$(PYTHON)),--exclude rucoal-py,)

.PHONY: build wheel fmt lint test ci

build:
	cargo build --workspace --all-targets --all-features $(NO_PY)
ifneq ($(PYTHON),0)
	maturin develop
endif

wheel:
	maturin build --release

fmt:
	cargo fmt --all
	ruff format python
	ruff check --fix python

lint:
	cargo fmt --all --check
	cargo clippy --workspace --all-targets --all-features $(NO_PY) -- -D warnings
	RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps $(NO_PY)
ifneq ($(PYTHON),0)
	ruff format --check python
	ruff check python
	ty check
endif

test: build
	cargo test --workspace --all-features $(NO_PY)
ifneq ($(PYTHON),0)
	pytest
endif

ci: lint test
