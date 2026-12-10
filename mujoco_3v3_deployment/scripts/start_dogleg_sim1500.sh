#!/usr/bin/env bash
set -eo pipefail
repository_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# 固定本次 IK 微调的新 1500 轮，不是用来继承的旧 model_1500_contactfix.pt。
export WHEELBIPE_RL_MODEL_PATH="${repository_root}/../wheeled-legged_RL/logs/rsl_rl/dogleg_flat_direct/2026-11-26_06-44-42_dogleg_contactfix_from1500_weights_20000_zero10_ik/exported/model_1500_ik.onnx"
echo "Dogleg simulation policy: ${WHEELBIPE_RL_MODEL_PATH}"
exec bash "${repository_root}/scripts/demo.sh" --dogleg "$@"
