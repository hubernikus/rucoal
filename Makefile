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

.PHONY: build wheel fmt lint test ci bench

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
ifneq ($(PYTHON),0)
	$(MATURIN_TARGET) pytest
endif

ci: lint test

# Rust timings, then the same cases through both Python APIs, in release builds.
bench:
	$(PIN) cargo bench -p rucoal --bench queries | tee target/bench_native.tsv
	$(MATURIN_TARGET) maturin develop --release
	OPENBLAS_NUM_THREADS=1 $(PIN) python bench/compare.py --native target/bench_native.tsv
