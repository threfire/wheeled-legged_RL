#!/usr/bin/env bash
# Independent new-model task. Does not load an old-model checkpoint.
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ISAACLAB_SH="${ISAACLAB_SH:-/workspace/isaaclab/isaaclab.sh}"
NUM_ENVS="${NUM_ENVS:-16384}"
MAX_ITERATIONS="${MAX_ITERATIONS:-6000}"
HEADLESS_MODE="${HEADLESS_MODE:-true}"
DEVICE="${DEVICE:-cuda:0}"
RUN_NAME="${RUN_NAME:-hpv2-250hz-${NUM_ENVS}-rollerfix}"
cd "${REPO_ROOT}"
export TERM=xterm-256color
export PYTHONPATH="${REPO_ROOT}/source/agent_world:${REPO_ROOT}/source/agent_tasks:${REPO_ROOT}/source/agent_rl:${REPO_ROOT}"
train_args=(--task=Robotics-Dogleg-Holepass-v2 --num_envs="${NUM_ENVS}"
  --max_iterations="${MAX_ITERATIONS}" --device="${DEVICE}"
  --run_name="${RUN_NAME}" --checkpoint_tag=hpv2)
case "${HEADLESS_MODE}" in
  true) export HEADLESS=1; train_args+=(--headless) ;;
  false) export HEADLESS=0 ;;
  *) echo "HEADLESS_MODE must be true or false" >&2; exit 1 ;;
esac
echo "New gas-slider Dogleg; four motor position + two wheel velocity actions; passive springs."
echo "Physics: 250 Hz (dt=0.004 s); policy: 50 Hz (decimation=5); contacts: 250 Hz; solver iterations: 12/6."
echo "PPO rollout: 24 control steps/env (0.48 s); gamma=0.99; lambda=0.95; termination persistence: 20 steps (0.4 s)."
echo "Both hip motors reference the chassis; XML zero at 125 mm; no default-pose offset; absolute target bounds +/-200 deg."
echo "Reset legs: 0.12-0.34 m; V14 pose/joint-velocity reset perturbations; gimbal yaw sampling +/-pi rad/s."
echo "Body height targets: 0.18-0.42 m (chassis hip reference height, not leg length)."
echo "All 8 chassis rollers count as undesired/reset contacts: penalty >3 N; reset >1 N with 0.4 s persistence."
echo "envs=${NUM_ENVS}; iterations=${MAX_ITERATIONS}; headless=${HEADLESS_MODE}; fresh weights/optimizer/iteration."
echo "TensorBoard run label: ${RUN_NAME} (override with RUN_NAME=... if needed)."
exec "${ISAACLAB_SH}" -p scripts/rsl_rl/train.py "${train_args[@]}" "$@"
