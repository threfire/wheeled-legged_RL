#!/usr/bin/env bash
set -eo pipefail
repository_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "${repository_root}/setup_ros_domain.bash"

# 保留原终端界面、状态切换及高度按键，只改变 WASD 的速度赋值方式。
# 速度上限、加速与松开减速在以下 YAML 中调整。
exec ros2 run keyboard_teleop keyboard_teleop_node --ros-args \
  --params-file "${repository_root}/src/tools/keyboard_teleop/config/keyboard_teleop_params.yaml" \
  -p prefix:=dogleg \
  -p min_height:=0.20 \
  -p max_height:=0.42 \
  "$@"
