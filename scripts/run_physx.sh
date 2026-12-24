#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Usage: PYTHON_BIN=/path/to/isaaclab/python bash scripts/run_physx.sh [--dry-run-preflight]
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
PY="${PYTHON_BIN:-python3}"
export PYTHONDONTWRITEBYTECODE="1"
export PYTHONPATH="${ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
exec "${PY}" -m d1_policy_m3e3.physx_player "$@"
