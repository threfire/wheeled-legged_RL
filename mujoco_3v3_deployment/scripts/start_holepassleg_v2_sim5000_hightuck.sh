#!/usr/bin/env bash
set -euo pipefail
repository_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export ROS_DOMAIN_ID="${WHEELBIPE_CLASSIC_MAP_DOMAIN_ID:-77}"
policy="${repository_root}/src/controllers/template_ros2_controller/policy/parallel/holepassleg-v2-5000-hland.onnx"
if [[ ! -f "${policy}" ]]; then
  echo "Holepass-v2 model_5000_hland ONNX is missing: ${policy}" >&2
  exit 1
fi
export WHEELBIPE_RL_MODEL_PATH="${policy}"
echo "Asset: holepassleg_v2"
echo "Policy: model_5000_hland.pt"
echo "High-tuck keyboard sequence: J immediately targets 0.60 m, then targets 0.18 m at the upward-speed peak"
exec bash "${repository_root}/scripts/demo.sh" --holepassleg-v2 --map --classic-viewer "$@"
