#!/usr/bin/env bash
# Holepass v2 airborne landing and high-to-low height pretraining.
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ISAACLAB_SH="${ISAACLAB_SH:-/workspace/isaaclab/isaaclab.sh}"
NUM_ENVS="${NUM_ENVS:-16384}"
MAX_ITERATIONS="${MAX_ITERATIONS:-6000}"
HEADLESS_MODE="${HEADLESS_MODE:-true}"
DEVICE="${DEVICE:-cuda:0}"
LANDING_RUN_NAME="${LANDING_RUN_NAME:-hpv2-landing-yaw01-from4500-${NUM_ENVS}}"
CHECKPOINT_PATH="${CHECKPOINT_PATH:-${REPO_ROOT}/logs/rsl_rl/holepassleg_v2_yaw_compare/2026-12-01_02-13-01_yaw01_from4000/model_4500_yaw01.pt}"
cd "${REPO_ROOT}"
export TERM=xterm-256color
export PYTHONPATH="${REPO_ROOT}/source/agent_world:${REPO_ROOT}/source/agent_tasks:${REPO_ROOT}/source/agent_rl:${REPO_ROOT}"
train_args=(--task=Robotics-Dogleg-Holepass-Landing-v2
  --num_envs="${NUM_ENVS}" --max_iterations="${MAX_ITERATIONS}" --device="${DEVICE}"
  --run_name="${LANDING_RUN_NAME}" --checkpoint_tag=landing --seed=42)
case "${HEADLESS_MODE}" in
  true) export HEADLESS=1; train_args+=(--headless) ;;
  false) export HEADLESS=0 ;;
  *) echo "HEADLESS_MODE must be true or false" >&2; exit 1 ;;
esac
[[ -f "${CHECKPOINT_PATH}" ]] || { echo "Checkpoint not found: ${CHECKPOINT_PATH}" >&2; exit 1; }
train_args+=(--checkpoint="${CHECKPOINT_PATH}" --resume_optimizer_only
  "env.rewards.track_ang_vel_z_square=-0.1" "env.rewards.track_lin_vel_xy_square=-1.0")
echo "Loading model and optimizer from ${CHECKPOINT_PATH}."
echo "Iteration and curriculum start at 0. Yaw square weight -0.1, linear square weight -1.0."
echo "V14 airborne reset starts at iteration 0 (30% of resets)."
echo "At iteration 1500, 15% of the remaining resets receive the high-to-low course."
echo "Dash, spin low, and spin mid are available from iteration 0."
exec "${ISAACLAB_SH}" -p scripts/rsl_rl/train.py "${train_args[@]}" "$@"
