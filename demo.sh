#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "$0")"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$PWD/.cache/beacon/uv}"
export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-$PWD/.cache/beacon/python}"

if [[ "${1:-}" == "--forecast" ]]; then
    shift
    export HF_HOME="${HF_HOME:-$PWD/.cache/beacon/chronos2}"
    exec uv run --locked --python 3.11 --extra forecast python -m beacon.forecast "$@"
fi

module=beacon.demo
if [[ "${1:-}" == "--webcam" ]]; then
    module=beacon.webcam
    shift
elif [[ "${1:-}" == "--video" ]]; then
    module=beacon.video
fi
exec uv run --locked --python 3.11 python -m "$module" "$@"
