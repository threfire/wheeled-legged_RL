#!/usr/bin/env bash
# GUI: one environment, manual USD Drive target control, passive gas springs.
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"
export TERM=xterm-256color
export HEADLESS=0
export PYTHONPATH="${REPO_ROOT}/source/agent_world:${REPO_ROOT}/source/agent_tasks:${REPO_ROOT}/source/agent_rl:${REPO_ROOT}"
exec "${ISAACLAB_SH:-/workspace/isaaclab/isaaclab.sh}" -p scripts/view_holepassleg_v2.py \
  --device="${DEVICE:-cpu}" "$@"
