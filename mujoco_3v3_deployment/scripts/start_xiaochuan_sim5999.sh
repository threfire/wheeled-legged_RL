#!/usr/bin/env bash
set -euo pipefail
repository_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
policy="${repository_root}/src/controllers/template_ros2_controller/policy/parallel/xiaochuan-5999.onnx"
if [[ ! -f "${policy}" ]]; then
  echo "Xiaochuan model_5999 policy is missing: ${policy}" >&2
  exit 1
fi
export WHEELBIPE_RL_MODEL_PATH="${policy}"
echo "Asset: xiaochuan convex-hull MJCF with cylindrical drive and guide wheels"
echo "Policy: model_5999.pt -> ${WHEELBIPE_RL_MODEL_PATH}"
exec bash "${repository_root}/scripts/demo.sh" --xiaochuan "$@"
