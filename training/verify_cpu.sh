#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# CPU-only verification of the standalone training/evaluation reproduction closure.
# Requires the training environment from environment/requirements-train.txt.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
PY="${PYTHON_BIN:-python3}"
export CUDA_VISIBLE_DEVICES=""
export PYTHONDONTWRITEBYTECODE="1"
"${PY}" "${ROOT}/tests/test_training_cpu_regression.py"
"${PY}" "${ROOT}/tests/test_supervisor_remediation_cpu.py"
"${PY}" "${ROOT}/tests/test_contract_guard_and_wall_recovery_cpu.py"
