#!/usr/bin/env bash
# Run a command in the rucoal dev container (a shell when no command is given).
set -euo pipefail
root=$(cd "$(dirname "$0")" && pwd)
image=rucoal-dev
docker build -q -t "$image" "$root" >/dev/null
tty=()
[ -t 0 ] && [ -t 1 ] && tty=(-it)
exec docker run --rm "${tty[@]}" \
    -u "$(id -u):$(id -g)" \
    -e HOME=/tmp \
    -e PYTHON="${PYTHON:-1}" \
    -v "$root:/work" \
    -v rucoal-cargo-registry:/opt/rust/cargo/registry \
    "$image" "${@:-bash}"
