#!/usr/bin/env bash
set -eo pipefail
repository_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "${repository_root}/setup_ros_domain.bash"
exec ros2 run keyboard_teleop keyboard_teleop_node --ros-args \
  --params-file "${repository_root}/src/tools/keyboard_teleop/config/keyboard_teleop_params.yaml" \
  -p prefix:=xiaochuan \
  -p max_lin_vel_x:=0.6 -p max_ang_vel_z:=1.5 \
  -p height_rate_in_continuous_mode:=0.02 \
  -p min_height:=0.11771 -p max_height:=0.21771 -p default_height:=0.14771 \
  -p enable_high_tuck_sequence:=true -p high_tuck_raise_height:=0.21771 \
  "$@"
