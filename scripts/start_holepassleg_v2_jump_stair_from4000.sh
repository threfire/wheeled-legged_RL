#!/usr/bin/env bash
# Holepass-v2 jump-to-stair curriculum, initialized from the 4000-step policy.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ISAACLAB_SH="${ISAACLAB_SH:-/workspace/isaaclab/isaaclab.sh}"
CHECKPOINT_PATH="${CHECKPOINT_PATH:-${REPO_ROOT}/logs/rsl_rl/holepassleg_v2/2026-12-02_22-03-08_hpv2-progressive-readyjump-5pct-16384-resume2000/model_4000_prog.pt}"
NUM_ENVS="${NUM_ENVS:-16384}"
MAX_ITERATIONS="${MAX_ITERATIONS:-3000}"
DEVICE="${DEVICE:-cuda:0}"
RUN_NAME="${JUMP_STAIR_RUN_NAME:-hpv2-jumpstair-targets-v2}"
CHECKPOINT_TAG="${CHECKPOINT_TAG:-jumpstair}"
TENSORBOARD_VIEW_ROOT="${TENSORBOARD_VIEW_ROOT:-${REPO_ROOT}/outputs/tensorboard/holepassleg_v2_yaw_view}"
TENSORBOARD_RUN_ALIAS="${TENSORBOARD_RUN_ALIAS:-hpv2-jumpstair-targets-v2}"

cd "${REPO_ROOT}"
[[ -f "${CHECKPOINT_PATH}" ]] || {
  echo "Checkpoint not found: ${CHECKPOINT_PATH}" >&2
  exit 1
}

export TERM=xterm-256color
export HEADLESS=1
export PYTHONPATH="${REPO_ROOT}/source/agent_world:${REPO_ROOT}/source/agent_tasks:${REPO_ROOT}/source/agent_rl:${REPO_ROOT}"

echo "Task: Robotics-Dogleg-Holepass-Jump-Stair-v2"
echo "Checkpoint: ${CHECKPOINT_PATH}"
echo "Restore: policy weights + optimizer; local curriculum iteration restarts at 0"
echo "Jump hard body-height reset: disabled; soft penalty below 17 cm remains."
echo "Stair-triggered jumps use the shared PUSH/FLIGHT/LAND course."
echo "Schedule: 0-499 in-place jump, root target 0.80 m / wheel-center target 0.45 m"
echo "Schedule: 500-1499 0.22 m platform; jump targets root=0.65 m, wheel center=0.32 m, pass peak=0.60 m."
echo "Schedule: 1500-2999 0.42 m platform; jump targets root=0.85 m, wheel center=0.52 m, pass peak=0.80 m."
echo "Environments: ${NUM_ENVS}; iterations: ${MAX_ITERATIONS}; headless=true"
echo "TensorBoard alias: ${TENSORBOARD_RUN_ALIAS} (shared 6007 dashboard)"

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
  --task=Robotics-Dogleg-Holepass-Jump-Stair-v2 \
  --num_envs="${NUM_ENVS}" \
  --max_iterations="${MAX_ITERATIONS}" \
  --device="${DEVICE}" \
  --run_name="${RUN_NAME}" \
  --checkpoint_tag="${CHECKPOINT_TAG}" \
  --seed=42 \
  --checkpoint="${CHECKPOINT_PATH}" \
  --resume_optimizer_only \
  --headless \
  "$@"
