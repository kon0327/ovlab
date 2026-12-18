#!/usr/bin/env bash
set -euo pipefail

repository_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repository_root"

# Never import packages or sitecustomize from a caller's development checkout.
exec python -I -B deploy/scripts/test-workspace.py "$@"
