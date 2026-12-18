#!/usr/bin/env bash
set -euo pipefail

repository_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repository_root"

project="ovlab-transport-smoke-$(python3 -c 'from uuid import uuid4; print(uuid4().hex[:12])')"
compose=(docker compose --project-name "$project" --file deploy/compose/compose.smoke.yaml)
(
  build_options=()
  if [[ -n "${OVLAB_SMOKE_NUMPY_WHEEL:-}" ]]; then
    wheels="$(mktemp -d)"
    wheel="$wheels/numpy-1.26.4-cp310-cp310-manylinux_2_17_x86_64.manylinux2014_x86_64.whl"
    trap 'rm -f -- "$wheel"; rmdir -- "$wheels"' EXIT
    cp -- "$OVLAB_SMOKE_NUMPY_WHEEL" "$wheel"
    build_options+=(--build-context "smoke_wheels=$wheels")
  fi
  docker build "${build_options[@]}" --file deploy/docker/Dockerfile.smoke --target smoke \
    --tag "${OVLAB_SMOKE_IMAGE:-ovlab-transport-smoke:local}" .
)
trap '"${compose[@]}" down --volumes' EXIT
"${compose[@]}" up --pull never --abort-on-container-exit --exit-code-from benchmark
