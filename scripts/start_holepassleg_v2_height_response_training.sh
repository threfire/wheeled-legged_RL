#!/usr/bin/env bash
# Height response, airborne landing, and high-to-low tuck pretraining.
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ISAACLAB_SH="${ISAACLAB_SH:-/workspace/isaaclab/isaaclab.sh}"
NUM_ENVS="${NUM_ENVS:-16384}"
MAX_ITERATIONS="${MAX_ITERATIONS:-6000}"
HEADLESS_MODE="${HEADLESS_MODE:-true}"
DEVICE="${DEVICE:-cuda:0}"
HEIGHT_RESPONSE_RUN_NAME="${HEIGHT_RESPONSE_RUN_NAME:-hpv2-height-landing-yaw01-from4500-${NUM_ENVS}}"
CHECKPOINT_PATH="${CHECKPOINT_PATH:-${REPO_ROOT}/logs/rsl_rl/holepassleg_v2_yaw_compare/2026-12-01_02-13-01_yaw01_from4000/model_4500_yaw01.pt}"
cd "${REPO_ROOT}"
export TERM=xterm-256color
export PYTHONPATH="${REPO_ROOT}/source/agent_world:${REPO_ROOT}/source/agent_tasks:${REPO_ROOT}/source/agent_rl:${REPO_ROOT}"
train_args=(--task=Robotics-Dogleg-Holepass-HeightResponse-v2
  --num_envs="${NUM_ENVS}" --max_iterations="${MAX_ITERATIONS}" --device="${DEVICE}"
  --run_name="${HEIGHT_RESPONSE_RUN_NAME}" --checkpoint_tag=hland --seed=42)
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
echo "1000+: 10% eligible samples, independent target heights from 26 to 34 cm."
echo "1500+: another 20% eligible samples, independent target heights from 18 to 42 cm."
echo "Reward the first 0.16 s of height-error reduction after each target change."
echo "2500+: V14 airborne reset on 30% of resets."
echo "4000+: high-to-low tuck on 15% of remaining grounded resets."
echo "Eligible normal/standing commands: |vx|<=1 m/s, |wz|<=1 rad/s, episode>=2 s; excludes dash/spin."
echo "Dash, spin low, and spin mid are available from iteration 0."
exec "${ISAACLAB_SH}" -p scripts/rsl_rl/train.py "${train_args[@]}" "$@"
