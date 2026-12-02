#!/usr/bin/env bash
# Progressive height-response, airborne landing, tuck-landing, and stationary-jump run.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ISAACLAB_SH="${ISAACLAB_SH:-/workspace/isaaclab/isaaclab.sh}"
NUM_ENVS="${NUM_ENVS:-16384}"
MAX_ITERATIONS="${MAX_ITERATIONS:-5000}"
DEVICE="${DEVICE:-cuda:0}"
RUN_NAME="${RUN_NAME:-hpv2-progressive-5000-${NUM_ENVS}}"
CHECKPOINT_PATH="${CHECKPOINT_PATH:-}"
TENSORBOARD_VIEW_ROOT="${TENSORBOARD_VIEW_ROOT:-${REPO_ROOT}/outputs/tensorboard/holepassleg_v2_yaw_view}"
TENSORBOARD_RUN_ALIAS="${TENSORBOARD_RUN_ALIAS:-hpv2-readyjump-5pct}"
RESUME_MODE="${RESUME_MODE:-optimizer_only}"

if [[ -z "${CHECKPOINT_PATH}" ]]; then
  echo "Set CHECKPOINT_PATH to the completed current run's final .pt checkpoint." >&2
  echo "This run restores policy weights and optimizer state, then starts iteration 0." >&2
  exit 2
fi

case "${RESUME_MODE}" in
  training)
    RESUME_ARGS=(--resume_training)
    ;;
  optimizer_only)
    RESUME_ARGS=(--resume_optimizer_only)
    ;;
  *)
    echo "RESUME_MODE must be training or optimizer_only" >&2
    exit 2
    ;;
esac

cd "${REPO_ROOT}"
[[ -f "${CHECKPOINT_PATH}" ]] || {
  echo "Checkpoint not found: ${CHECKPOINT_PATH}" >&2
  exit 1
}

export TERM=xterm-256color
export HEADLESS=1
export PYTHONPATH="${REPO_ROOT}/source/agent_world:${REPO_ROOT}/source/agent_tasks:${REPO_ROOT}/source/agent_rl:${REPO_ROOT}"

echo "Task: Robotics-Dogleg-Holepass-Progressive-Pretraining-v2"
echo "Policy weights and optimizer: ${CHECKPOINT_PATH}"
echo "Resume mode: ${RESUME_MODE}; max iteration=${MAX_ITERATIONS}; envs=${NUM_ENVS}."
echo "From iteration 0, dash, spin_low, and spin_mid each use 5% of eligible non-standing command envs."
echo "6007 TensorBoard alias: ${TENSORBOARD_RUN_ALIAS}"
echo "200+: simple high-speed height steps on 20% of eligible normal-command envs."
echo "700+: advanced high-speed height steps on another 20%; simple steps remain active."
echo "1200+: V14-style airborne landing resets (30%)."
echo "1700+: high-tuck course on 15% of eligible grounded resets, split evenly between the prior grounded start and a wheel-clear airborne start at 45-55 cm."
echo "2200+: stationary jump tier 1 on 20% of resets, vx=wz=0; target root peak=45 cm and wheel-center height=15 cm."
echo "2700+: jump tier 2 targets 55 cm root peak and 25 cm wheel-center height."
echo "3200+: jump tier 3 targets 65 cm root peak and 35 cm wheel-center height."
echo "Jump envs hold an 18 cm target until grounded/upright/low-speed for 0.2 s; then the jump flag is set and push starts immediately, with no extra delay."
echo "Flight/landing use contact detection; 16.5 cm remains the hard body-height protection."
echo "Training ends after 5000 new iterations by default."

# 6007 already watches this directory. Add a clean alias as soon as the new
# timestamped run directory appears; TensorBoard follows the symlink on reload.
(
  for _ in $(seq 1 180); do
    run_dir=$(find "${REPO_ROOT}/logs/rsl_rl/holepassleg_v2" -mindepth 1 -maxdepth 1 \
      -type d -name "*_${RUN_NAME}" -printf '%T@ %p\n' | sort -nr | head -n 1 | cut -d' ' -f2-)
    if [[ -n "${run_dir}" ]]; then
      mkdir -p "${TENSORBOARD_VIEW_ROOT}"
      ln -sfn "${run_dir}" "${TENSORBOARD_VIEW_ROOT}/${TENSORBOARD_RUN_ALIAS}"
      exit 0
    fi
    sleep 1
  done
) >/dev/null 2>&1 &

exec "${ISAACLAB_SH}" -p scripts/rsl_rl/train.py \
  --task=Robotics-Dogleg-Holepass-Progressive-Pretraining-v2 \
  --num_envs="${NUM_ENVS}" \
  --max_iterations="${MAX_ITERATIONS}" \
  --device="${DEVICE}" \
  --run_name="${RUN_NAME}" \
  --checkpoint_tag=prog \
  --seed=42 \
  --checkpoint="${CHECKPOINT_PATH}" \
  "${RESUME_ARGS[@]}" \
  --headless \
  "$@"
