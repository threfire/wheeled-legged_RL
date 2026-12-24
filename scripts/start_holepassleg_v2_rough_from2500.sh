#!/usr/bin/env bash
# Holepass-v2 rough locomotion initialized from the current 2500 jump checkpoint.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ISAACLAB_SH="${ISAACLAB_SH:-/workspace/isaaclab/isaaclab.sh}"
CHECKPOINT_PATH="${CHECKPOINT_PATH:-${REPO_ROOT}/logs/rsl_rl/holepassleg_v2/2026-12-10_15-24-12_jupyter-wue549eu-pjkbk2dn/model_2500_mjump.pt}"
NUM_ENVS="${NUM_ENVS:-8192}"
MAX_ITERATIONS="${MAX_ITERATIONS:-6000}"
DEVICE="${DEVICE:-cuda:0}"
RUN_NAME="${RUN_NAME:-hpv2-rough-from2500}"
TENSORBOARD_VIEW_ROOT="${TENSORBOARD_VIEW_ROOT:-${REPO_ROOT}/outputs/tensorboard/holepassleg_v2_yaw_view}"
TENSORBOARD_RUN_ALIAS="${TENSORBOARD_RUN_ALIAS:-hpv2-rough-from2500}"

cd "${REPO_ROOT}"
[[ -f "${CHECKPOINT_PATH}" ]] || {
  echo "Checkpoint not found: ${CHECKPOINT_PATH}" >&2
  exit 1
}

export TERM=xterm-256color
export HEADLESS=1
export PYTHONPATH="${REPO_ROOT}/source/agent_world:${REPO_ROOT}/source/agent_tasks:${REPO_ROOT}/source/agent_rl:${REPO_ROOT}"

echo "Task: Robotics-Dogleg-Holepass-Rough-v2"
echo "Checkpoint: ${CHECKPOINT_PATH} (policy weights only; fresh optimizer/iteration)"
echo "Terrain: V14 RM rotation-rough curriculum; Holepass-v2 CAD/IK/rewards/actuators."
echo "Commands: V14 dash + spin_low + spin_mid from iteration 0."
echo "Jump retention: 5% total (about 3.3% in-place, 1.7% low-speed moving)."
echo "Airborne recovery resets/state machine: enabled from iteration 0."
echo "Environments: ${NUM_ENVS}; new iterations: ${MAX_ITERATIONS}; headless=true"
echo "TensorBoard alias: ${TENSORBOARD_RUN_ALIAS} (shared dashboard)"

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
  --task=Robotics-Dogleg-Holepass-Rough-v2 \
  --num_envs="${NUM_ENVS}" \
  --max_iterations="${MAX_ITERATIONS}" \
  --device="${DEVICE}" \
  --run_name="${RUN_NAME}" \
  --checkpoint_tag=rough \
  --seed=42 \
  --checkpoint="${CHECKPOINT_PATH}" \
  --headless \
  "$@"
