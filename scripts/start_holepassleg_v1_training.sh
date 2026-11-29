#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ISAACLAB_SH="${ISAACLAB_SH:-/workspace/isaaclab/isaaclab.sh}"
TASK="Robotics-Dogleg-Holepass-v1"
# Train from random initialization; no checkpoint or restored training state.
NUM_ENVS="${NUM_ENVS:-16384}"
MAX_ITERATIONS="${MAX_ITERATIONS:-6000}"
# Use a task-specific variable so a platform RUN_NAME cannot disguise this run.
HOLEPASS_RUN_NAME="${HOLEPASS_RUN_NAME:-holepass_v1_scratch_jump1000}"
HEADLESS_MODE="${HEADLESS_MODE:-true}"
DEVICE="${DEVICE:-cuda:0}"

[[ -x "${ISAACLAB_SH}" ]] || { echo "Isaac Lab launcher missing: ${ISAACLAB_SH}" >&2; exit 1; }
case "${HEADLESS_MODE}" in
  true) export HEADLESS=1 ;;
  false) export HEADLESS=0 ;;
  *) echo "HEADLESS_MODE must be true or false" >&2; exit 1 ;;
esac
cd "${REPO_ROOT}"
export TERM=xterm-256color
export PYTHONPATH="${REPO_ROOT}/source/agent_world:${REPO_ROOT}/source/agent_tasks:${REPO_ROOT}/source/agent_rl:${REPO_ROOT}"
echo "Task: ${TASK}; envs=${NUM_ENVS}; new iterations=${MAX_ITERATIONS}; headless=${HEADLESS_MODE}"
echo "Random initialization; no checkpoint loaded; fresh optimizer and iteration 0."
echo "Contactfix half-mesh/half-box asset; reset leg length 0.13-0.39 m; no recovery course."
echo "One-policy jump: 15% reset samples at iterations 1000-1999; 30% from iteration 2000; once per selected episode."
echo "TensorBoard directory: ${REPO_ROOT}/logs/rsl_rl/holepass_v1"
train_args=(
  --task="${TASK}" --num_envs="${NUM_ENVS}" --max_iterations="${MAX_ITERATIONS}"
  --run_name="${HOLEPASS_RUN_NAME}"
  --checkpoint_tag=hole --device="${DEVICE}"
)
if [[ "${HEADLESS_MODE}" == true ]]; then train_args+=(--headless); fi
exec "${ISAACLAB_SH}" -p scripts/rsl_rl/train.py "${train_args[@]}" "$@"
