#!/usr/bin/env bash
set -eo pipefail
repository_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export ROS_DOMAIN_ID="${WHEELBIPE_CLASSIC_MAP_DOMAIN_ID:-77}"
source "${repository_root}/setup_ros_domain.bash"
exec ros2 run keyboard_teleop keyboard_teleop_node --ros-args \
  --params-file "${repository_root}/src/tools/keyboard_teleop/config/keyboard_teleop_params.yaml" \
  -p prefix:=holepassleg_v2 \
  -p height_rate_in_continuous_mode:=0.15 \
  -p min_height:=0.17 -p max_height:=0.50 \
  "$@"
