#!/usr/bin/env bash
# GUI preview of five selected envs; all other envs remain in physics/PPO training.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ISAACLAB_SH="${ISAACLAB_SH:-/workspace/isaaclab/isaaclab.sh}"
CHECKPOINT_PATH="${CHECKPOINT_PATH:-${REPO_ROOT}/logs/rsl_rl/holepassleg_v2/2026-12-02_22-03-08_hpv2-progressive-readyjump-5pct-16384-resume2000/model_4000_prog.pt}"
NUM_ENVS="${NUM_ENVS:-16384}"
MAX_ITERATIONS="${MAX_ITERATIONS:-3000}"
DEVICE="${DEVICE:-cuda:0}"
RUN_NAME="${RUN_NAME:-hpv2-jumpstair-from4000-preview5}"
CHECKPOINT_TAG="${CHECKPOINT_TAG:-jumpstair}"

cd "${REPO_ROOT}"
[[ -f "${CHECKPOINT_PATH}" ]] || {
  echo "Checkpoint not found: ${CHECKPOINT_PATH}" >&2
  exit 1
}

export TERM=xterm-256color
export PYTHONPATH="${REPO_ROOT}/source/agent_world:${REPO_ROOT}/source/agent_tasks:${REPO_ROOT}/source/agent_rl:${REPO_ROOT}"

echo "Task: Robotics-Dogleg-Holepass-Jump-Stair-v2"
echo "GUI preview: env_0, env_1, env_2, env_3, env_4"
echo "Physics/PPO training: ${NUM_ENVS} environments; ${MAX_ITERATIONS} iterations"
echo "Checkpoint: ${CHECKPOINT_PATH}"
echo "The other environments are hidden from rendering, but remain in physics and PPO rollouts."

exec env HEADLESS=0 "${ISAACLAB_SH}" -p scripts/rsl_rl/train.py \
  --task=Robotics-Dogleg-Holepass-Jump-Stair-v2 \
  --num_envs="${NUM_ENVS}" \
  --max_iterations="${MAX_ITERATIONS}" \
  --device="${DEVICE}" \
  --run_name="${RUN_NAME}" \
  --checkpoint_tag="${CHECKPOINT_TAG}" \
  --seed=42 \
  --checkpoint="${CHECKPOINT_PATH}" \
  --resume_optimizer_only \
  --rendering_mode=performance \
  --preview_env_indices=0,1,2,3,4 \
  --preview_width=1280 \
  --preview_height=720 \
  --preview_render_interval=20 \
  "$@"
