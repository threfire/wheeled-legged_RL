#!/usr/bin/env bash
# 复用整车课程。首阶段加载单帧权重并新建优化器，第二阶段接续 History 优化器。
set -euo pipefail
export HPV3_HISTORY=1
exec bash "$(dirname "${BASH_SOURCE[0]}")/start_holepassleg_v3_mjump_terrain_curriculum.sh"
