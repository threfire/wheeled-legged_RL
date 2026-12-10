#!/usr/bin/env bash
set -euo pipefail
repository_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export ROS_DOMAIN_ID="${WHEELBIPE_CLASSIC_MAP_DOMAIN_ID:-77}"
policy="${repository_root}/src/controllers/template_ros2_controller/policy/parallel/holepassleg-v2-1000.onnx"
if [[ ! -f "${policy}" ]]; then
  echo "Holepass-leg v2 policy is missing: ${policy}" >&2
  exit 1
fi
export WHEELBIPE_RL_MODEL_PATH="${policy}"
echo "Asset: holepassleg_v2 (separate from legacy dogleg)"
echo "Policy: model_1000_hpv2.pt -> ${WHEELBIPE_RL_MODEL_PATH}"
exec bash "${repository_root}/scripts/demo.sh" --holepassleg-v2 --map --classic-viewer "$@"
