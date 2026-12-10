#!/usr/bin/env bash
set -euo pipefail
repository_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export ROS_DOMAIN_ID="${WHEELBIPE_CLASSIC_MAP_DOMAIN_ID:-77}"
policy="${repository_root}/src/controllers/template_ros2_controller/policy/parallel/holepassleg-v2-4000-hland.onnx"
if [[ ! -f "${policy}" ]]; then
  echo "Holepass-v2 model_4000_hland ONNX is missing: ${policy}" >&2
  exit 1
fi
export WHEELBIPE_RL_MODEL_PATH="${policy}"
echo "Asset: holepassleg_v2"
echo "Policy: holepassleg_v2 height-landing run, model_4000_hland.pt"
echo "Keyboard key I requests an Isaac-style airborne reset."
exec bash "${repository_root}/scripts/demo.sh" --holepassleg-v2 --map --classic-viewer "$@"
