# Run inside the dev container: ./dev.sh make <target>
# PYTHON=0 skips building and checking the Python bindings.
PYTHON ?= 1
# pipefail so `make bench` fails when the Rust bench fails under tee.
SHELL := /bin/bash
.SHELLFLAGS := -o pipefail -c
# BENCH_CPU=<n> pins the benchmarks to one core, e.g. a performance core of a hybrid CPU.
BENCH_CPU ?=
PIN := $(if $(BENCH_CPU),taskset -c $(BENCH_CPU),)
# maturin sets PYO3_* env vars that dirty pyo3 in target/, so it gets its own target dir.
MATURIN_TARGET := CARGO_TARGET_DIR=target/maturin
NO_PY := $(if $(filter 0,$(PYTHON)),--exclude rucoal-py,)

# Docs tools live in a venv on the cargo registry volume, one per Python and requirements
# version: a venv does not survive a Python upgrade of the image.
DOCS_VENV := /opt/rust/cargo/registry/docs-venv-$(shell { python3 --version; cat docs/requirements.txt; } | sha256sum | cut -c1-12)

.PHONY: build wheel fmt lint test ci bench media docs docs-serve readmes

build:
	cargo build --workspace --all-targets --all-features $(NO_PY)
ifneq ($(PYTHON),0)
	$(MATURIN_TARGET) maturin develop
endif

wheel:
	maturin build --release

fmt:
	cargo fmt --all
	ruff format
	ruff check --fix

lint:
	python3 scripts/readme_variants.py --check
	cargo fmt --all --check
	cargo clippy --workspace --all-targets --all-features $(NO_PY) -- -D warnings
	RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps $(NO_PY)
ifneq ($(PYTHON),0)
	ruff format --check
	ruff check
	ty check
endif

test: build
	cargo test --workspace --all-features $(NO_PY)
	for e in crates/rucoal/examples/*.rs; do cargo run -q -p rucoal --example "$$(basename "$$e" .rs)" >/dev/null; done
ifneq ($(PYTHON),0)
	$(MATURIN_TARGET) pytest
endif

ci: lint test

# Writes the crates.io and PyPI READMEs from README.md; lint fails when they are stale.
readmes:
	python3 scripts/readme_variants.py

# Rust timings, then the same cases through both Python APIs, in release builds.
bench:
	$(PIN) cargo bench -p rucoal --bench queries | tee target/bench_native.tsv
	$(MATURIN_TARGET) maturin develop --release
	OPENBLAS_NUM_THREADS=1 $(PIN) python bench/compare.py --native target/bench_native.tsv

$(DOCS_VENV)/.installed: docs/requirements.txt
	python3 -m venv $(DOCS_VENV)
	$(DOCS_VENV)/bin/pip install -q -r docs/requirements.txt
	touch $@

# Renders docs/media and checks it; fails on a missing, unused, oversized, blank, clipped,
# off-colour, non-deterministic or not seamlessly looping animation.
media: $(DOCS_VENV)/.installed
	$(MATURIN_TARGET) maturin develop -q --release --skip-install
	PYTHONPATH=python $(DOCS_VENV)/bin/python docs/render/render.py docs/media

docs: media
	$(DOCS_VENV)/bin/mkdocs build --strict

# Live reload on port 8000; RUCOAL_PORT=8000 ./dev.sh make docs-serve publishes it.
docs-serve: media
	$(DOCS_VENV)/bin/mkdocs serve -a 0.0.0.0:8000
