#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ISAACLAB_SH="${ISAACLAB_SH:-/workspace/isaaclab/isaaclab.sh}"
TASK="Robotics-Dogleg-Holepass-JumpHeight-Finetune-v1"
CHECKPOINT="${CHECKPOINT:-${REPO_ROOT}/logs/rsl_rl/holepass_v1/2026-11-28_00-46-29_holepass_v1_scratch_jump1000/model_3000_hole.pt}"
NUM_ENVS="${NUM_ENVS:-16384}"
MAX_ITERATIONS="${MAX_ITERATIONS:-3000}"
RUN_NAME="${RUN_NAME:-holepassleg_v1_jumpheight_from3000}"
HEADLESS_MODE="${HEADLESS_MODE:-true}"
DEVICE="${DEVICE:-cuda:0}"

[[ -x "${ISAACLAB_SH}" ]] || { echo "Isaac Lab launcher missing: ${ISAACLAB_SH}" >&2; exit 1; }
[[ -f "${CHECKPOINT}" ]] || { echo "Checkpoint missing: ${CHECKPOINT}" >&2; exit 1; }
case "${HEADLESS_MODE}" in
  true) export HEADLESS=1 ;;
  false) export HEADLESS=0 ;;
  *) echo "HEADLESS_MODE must be true or false" >&2; exit 1 ;;
esac

cd "${REPO_ROOT}"
export TERM=xterm-256color
export PYTHONPATH="${REPO_ROOT}/source/agent_world:${REPO_ROOT}/source/agent_tasks:${REPO_ROOT}/source/agent_rl:${REPO_ROOT}"
echo "Task: ${TASK}; envs=${NUM_ENVS}; new iterations=${MAX_ITERATIONS}; headless=${HEADLESS_MODE}"
echo "Checkpoint: ${CHECKPOINT} (restore policy, optimizer and iteration counter)"
echo "Jump reset fraction: 30% from restored iteration 3000 onward; success requires peak root height >= 0.45 m."
echo "Dash, spin_low and spin_mid curricula: disabled."
echo "Asset: contactfix half-mesh/half-box; reset leg length 0.13-0.39 m; no recovery course."

train_args=(
  --task="${TASK}" --num_envs="${NUM_ENVS}" --max_iterations="${MAX_ITERATIONS}"
  --checkpoint="${CHECKPOINT}" --run_name="${RUN_NAME}"
  --checkpoint_tag=jump45 --resume_training --device="${DEVICE}"
)
if [[ "${HEADLESS_MODE}" == true ]]; then train_args+=(--headless); fi
exec "${ISAACLAB_SH}" -p scripts/rsl_rl/train.py "${train_args[@]}" "$@"
