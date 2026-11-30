#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export UV_CACHE_DIR="${UV_CACHE_DIR:-/workspace/.cache/uv}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-/workspace/.cache}"
export YOLO_CONFIG_DIR="${YOLO_CONFIG_DIR:-/workspace/.config/ultralytics}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/workspace/.cache/matplotlib}"
export MPLBACKEND=Agg
mkdir -p "$UV_CACHE_DIR" "$XDG_CACHE_HOME" "$YOLO_CONFIG_DIR" "$MPLCONFIGDIR" local/weights
if [ ! -x .venv/bin/python ]; then uv venv --python python3 .venv; fi
uv pip install --python .venv/bin/python --index-url https://download.pytorch.org/whl/cpu 'torch==2.5.1+cpu' 'torchvision==0.20.1+cpu'
# Install remaining resolved packages from PyPI without replacing CPU PyTorch.
cv_requirements_file=$(mktemp)
trap 'rm -f "$cv_requirements_file"' EXIT
sed '/^torch==/d; /^torchvision==/d' football_final/requirements-lock.txt > "$cv_requirements_file"
uv pip install --python .venv/bin/python --index-url https://pypi.org/simple --no-deps -r "$cv_requirements_file"
uv pip check --python .venv/bin/python
.venv/bin/python -m pytest football_final/tests -q
