#!/usr/bin/env bash
set -eo pipefail
repository_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# 本次训练 5000 轮 checkpoint 的独立导出，文件旁 JSON 记录源 PT 和 SHA256。
export WHEELBIPE_RL_MODEL_PATH="${repository_root}/../wheeled-legged_RL/logs/rsl_rl/dogleg_flat_direct/2026-11-26_06-44-42_dogleg_contactfix_from1500_weights_20000_zero10_ik/exported/model_5000_ik.onnx"
echo "Dogleg simulation checkpoint: model_5000_ik.pt"
echo "Dogleg simulation policy: ${WHEELBIPE_RL_MODEL_PATH}"
exec bash "${repository_root}/scripts/demo.sh" --dogleg "$@"
