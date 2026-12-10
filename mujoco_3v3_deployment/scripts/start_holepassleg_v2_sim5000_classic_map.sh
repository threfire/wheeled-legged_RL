#!/usr/bin/env bash
set -euo pipefail
repository_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export ROS_DOMAIN_ID="${WHEELBIPE_CLASSIC_MAP_DOMAIN_ID:-77}"
policy="${repository_root}/src/controllers/template_ros2_controller/policy/parallel/holepassleg-v2-5000-hland.onnx"
scene="${repository_root}/src/resources/robot_descriptions/holepassleg_v2/mjcf/holepassleg_v2_map.xml"
if [[ ! -f "${policy}" ]]; then
  echo "Holepass-v2 model_5000_hland ONNX is missing: ${policy}" >&2
  exit 1
fi
if [[ ! -f "${scene}" ]]; then
  echo "Holepass-v2 map scene is missing: ${scene}" >&2
  echo "Run ./scripts/prepare_holepassleg_v2_map_scene.py first." >&2
  exit 1
fi
export WHEELBIPE_RL_MODEL_PATH="${policy}"
echo "Policy: model_5000_hland.pt"
echo "Scene: Holepass-v2 on the 3v3 STL map"
echo "Viewer: native MuJoCo UI with side panels"
exec bash "${repository_root}/scripts/demo.sh" --holepassleg-v2 --map --classic-viewer "$@"
