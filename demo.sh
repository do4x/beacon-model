#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "$0")"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$PWD/.cache/beacon/uv}"
export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-$PWD/.cache/beacon/python}"
exec uv run --locked --python 3.11 python -m beacon.demo "$@"
