#!/usr/bin/env bash
set -euo pipefail
repository_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export ROS_DOMAIN_ID="${WHEELBIPE_CLASSIC_MAP_DOMAIN_ID:-77}"
policy="${repository_root}/src/controllers/template_ros2_controller/policy/parallel/holepassleg-v2-4000-prog.onnx"
scene="${repository_root}/src/resources/robot_descriptions/holepassleg_v2/mjcf/holepassleg_v2_map.xml"
if [[ ! -f "${policy}" ]]; then
  echo "Holepass-v2 model_4000_prog ONNX is missing: ${policy}" >&2
  exit 1
fi
if [[ ! -f "${scene}" ]]; then
  echo "Holepass-v2 3v3 map scene is missing: ${scene}" >&2
  exit 1
fi
export WHEELBIPE_RL_MODEL_PATH="${policy}"
echo "Policy: model_4000_prog.pt -> ${policy}"
echo "Scene: Holepass-v2 on the 3v3 STL map"
echo "Viewer: native MuJoCo UI with side panels"
exec bash "${repository_root}/scripts/demo.sh" --holepassleg-v2 --map --classic-viewer "$@"
