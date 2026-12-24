#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# CPU-only release checks: SHA-256 manifest, actor/interface parity, command semantics.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
PY="${PYTHON_BIN:-python3}"
export CUDA_VISIBLE_DEVICES=""
export PYTHONDONTWRITEBYTECODE="1"
export PYTHONPATH="${ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
"${PY}" "${ROOT}/tests/test_cpu_parity.py"
"${PY}" "${ROOT}/tests/test_release_hygiene.py"
