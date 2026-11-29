#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ISAACLAB_SH="${ISAACLAB_SH:-/workspace/isaaclab/isaaclab.sh}"
TASK="Robotics-Dogleg-Holepass-JumpRefine-v1"
CHECKPOINT="${CHECKPOINT:-${REPO_ROOT}/logs/rsl_rl/holepass_v1/2026-11-28_12-33-59_jupyter-rrpa11bj-6bzqx629/model_2999_hcurr.pt}"
NUM_ENVS="${NUM_ENVS:-16384}"
MAX_ITERATIONS="${MAX_ITERATIONS:-6000}"
RUN_NAME="${RUN_NAME:-holepassleg_v1_jump_refine_gas_spring_from2999}"
CHECKPOINT_TAG="${CHECKPOINT_TAG:-jumpref}"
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
echo "Checkpoint: ${CHECKPOINT} (policy weights only; fresh optimizer and local iteration 0)"
echo "Isaac Lab gas springs are enabled by default. Set env.virtual_gas_spring_enabled=false for a comparison run."
echo "Iterations 0-999 train ordinary flat locomotion. From iteration 1000, 25% of resets use in-place jumps and 5% use moving jumps."
echo "Ordinary height target: 0.20-0.42 m."
echo "Jump root-height target: fixed 0.45 m; no 0.50/0.55 m stages."
echo "Success: first flight reaches 0.45 m, lasts at least 0.08 s, rises at least 0.02 m after liftoff, tucks both legs below 0.20 m in the same step, and ends in a stable landing."
echo "Rewards: upward push/liftoff, supported leg extension speed/length/symmetry, gentle push-contact duration penalty, upright posture and roll control, peak progress, wheel clearance, tuck, and stable landing."
echo "Timing/safety: takeoff <=0.6 s; total <=1.6 s; stable landing 0.2 s; soft 0.190 m / hard 0.175 m."
echo "Default terrain curriculum: 20% of resets from iteration 2500 through 5999 use a platform, with a 6 s timeout."
echo "Iterations 2500-3499 use a 0.15 m platform and 0.80-1.80 m/s. Iterations 3500-5999 use 0.20 m and 0.50-2.00 m/s."
echo "Platform resets draw a front-edge distance of 1.50-2.50 m."
echo "By default, half of platform resets draw an external jump flag trigger 0.50-0.70 m from the front edge. The other half use ordinary control throughout."
echo "Undesired-contact penalty remains enabled. envs=${NUM_ENVS}; iterations=${MAX_ITERATIONS}; headless=${HEADLESS_MODE}."

train_args=(
  --task="${TASK}"
  --num_envs="${NUM_ENVS}"
  --max_iterations="${MAX_ITERATIONS}"
  --checkpoint="${CHECKPOINT}"
  --run_name="${RUN_NAME}"
  --checkpoint_tag="${CHECKPOINT_TAG}"
  --device="${DEVICE}"
)
# Passing --checkpoint alone imports policy tensors only. Do not add either
# --resume_training or --resume_iteration_only: both restore old progress.
if [[ "${HEADLESS_MODE}" == true ]]; then
  train_args+=(--headless)
fi
exec "${ISAACLAB_SH}" -p scripts/rsl_rl/train.py "${train_args[@]}" "$@"
