# Installation

## Python

Wheels on PyPI cover Linux (glibc and musl), macOS and Windows, on x86-64 and ARM64,
for Python 3.12 or newer.

```sh
pip install rucoal
```

The only runtime dependency is NumPy.
Type stubs ship with the package.

## Rust

```sh
cargo add rucoal
cargo add rucoal --features serde  # optional: serde support
```

The crate needs Rust 1.100 or newer.
The API reference is on [docs.rs](https://docs.rs/rucoal).

## From source

See [Contributing](contributing.md).
