#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ISAACLAB_SH="${ISAACLAB_SH:-/workspace/isaaclab/isaaclab.sh}"
TASK="Robotics-Dogleg-Holepass-JumpHeight-Curriculum-v1"
CHECKPOINT="${CHECKPOINT:-${REPO_ROOT}/logs/rsl_rl/holepass_v1/2026-11-28_09-45-35_jupyter-rrpa11bj-6bzqx629/model_4500_jump45gui.pt}"
NUM_ENVS="${NUM_ENVS:-16384}"
MAX_ITERATIONS="${MAX_ITERATIONS:-3000}"
RUN_NAME="${RUN_NAME:-holepassleg_v1_height_curriculum_from4500_weights}"
CHECKPOINT_TAG="${CHECKPOINT_TAG:-hcurr}"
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

echo "Task: ${TASK}"
echo "Checkpoint: ${CHECKPOINT}"
echo "Policy weights only: fresh optimizer and local iteration counter start at 0."
echo "Height target: 0.45 m for iterations 0-999; 0.50 m from 1000; 0.55 m from 2000."
echo "Jump split: 20% zero-command in-place jumps + 10% moving jumps."
echo "Jump timing: takeoff <=0.6 s; complete <=1.6 s; landing stable 0.2 s."
echo "Jump safety: soft 0.190 m; hard 0.175 m for 0.10 s; undesired-contact penalty retained."
echo "Training: ${MAX_ITERATIONS} fresh iterations; envs=${NUM_ENVS}; headless=${HEADLESS_MODE}."
echo "New checkpoints use suffix: _${CHECKPOINT_TAG}.pt"

train_args=(
  --task="${TASK}"
  --num_envs="${NUM_ENVS}"
  --max_iterations="${MAX_ITERATIONS}"
  --checkpoint="${CHECKPOINT}"
  --run_name="${RUN_NAME}"
  --checkpoint_tag="${CHECKPOINT_TAG}"
  --device="${DEVICE}"
)
# Deliberately omit --resume_training and --resume_iteration_only.  Passing
# only --checkpoint loads policy tensors, while PPO optimizer/iteration start
# fresh as requested.
if [[ "${HEADLESS_MODE}" == true ]]; then
  train_args+=(--headless)
fi
exec "${ISAACLAB_SH}" -p scripts/rsl_rl/train.py "${train_args[@]}" "$@"
