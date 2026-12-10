#!/usr/bin/env bash
set -euo pipefail
repository_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export WHEELBIPE_RL_MODEL_PATH="${repository_root}/src/controllers/template_ros2_controller/policy/parallel/xiaochuan-1000.onnx"
exec bash "${repository_root}/scripts/demo.sh" --xiaochuan "$@"
