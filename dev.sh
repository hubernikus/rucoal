#!/usr/bin/env bash
# Run a command in the rucoal dev container (a shell when no command is given).
# CARGO_BUILD_JOBS defaults to the cores divided by the running rucoal containers + 1,
# so parallel worktrees share the machine instead of each using every core.
# RUCOAL_PORT=<n> publishes the container's port 8000 (make docs-serve) on localhost:n.
# RUCOAL_SKIP_IMAGE_BUILD=1 uses the existing rucoal-dev image as is (CI loads it from its cache).
set -euo pipefail
root=$(cd "$(dirname "$0")" && pwd)
image=rucoal-dev
[ "${RUCOAL_SKIP_IMAGE_BUILD:-0}" = 1 ] || docker build -q -t "$image" "$root" >/dev/null
if [ -z "${CARGO_BUILD_JOBS:-}" ]; then
    running=$(docker ps -q --filter ancestor="$image" | wc -l)
    CARGO_BUILD_JOBS=$(($(nproc) / (running + 1)))
    [ "$CARGO_BUILD_JOBS" -ge 1 ] || CARGO_BUILD_JOBS=1
fi
tty=()
[ -t 0 ] && [ -t 1 ] && tty=(-it)
ports=()
[ -n "${RUCOAL_PORT:-}" ] && ports=(-p "127.0.0.1:$RUCOAL_PORT:8000")
exec docker run --rm "${tty[@]}" "${ports[@]}" \
    -u "$(id -u):$(id -g)" \
    -e HOME=/tmp \
    -e PYTHON="${PYTHON:-1}" \
    -e CARGO_BUILD_JOBS="$CARGO_BUILD_JOBS" \
    -v "$root:/work" \
    -v rucoal-cargo-registry:/opt/rust/cargo/registry \
    "$image" "${@:-bash}"
