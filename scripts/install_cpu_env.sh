#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Create a local CPU-only virtual environment and install this package editable.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
PY="${PYTHON_BIN:-python3}"
cd "${ROOT}"
"${PY}" -m venv .venv-cpu
.venv-cpu/bin/python -m pip install --upgrade pip
.venv-cpu/bin/python -m pip install -r environment/requirements-cpu.txt
.venv-cpu/bin/python -m pip install --no-deps -e .
echo "Installed CPU environment in ${ROOT}/.venv-cpu"
