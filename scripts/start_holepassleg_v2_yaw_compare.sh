#!/usr/bin/env bash
set -euo pipefail

usage() {
  echo "Usage: $0 {-1|-0.1|--linear-and-yaw}" >&2
  exit 2
}

[[ $# -eq 1 ]] || usage
linear_weight=-1.0
case "$1" in
  -1) yaw_weight=-1.0; checkpoint_tag=yaw1 ;;
  -0.1) yaw_weight=-0.1; checkpoint_tag=yaw01 ;;
  --linear-and-yaw)
    yaw_weight=-0.1
    linear_weight=-0.1
    checkpoint_tag=lin01yaw01
    ;;
  *) usage ;;
esac

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
isaaclab_launcher="${ISAACLAB_SH:-/workspace/isaaclab/isaaclab.sh}"
checkpoint="${repo_root}/logs/rsl_rl/holepassleg_v2/2026-11-30_06-25_hpv2-250hz-16k-pre-rollerfix/model_4000_hpv2.pt"
[[ -x "${isaaclab_launcher}" ]] || { echo "Isaac Lab launcher not found: ${isaaclab_launcher}" >&2; exit 1; }
[[ -r "${checkpoint}" ]] || { echo "Checkpoint not readable: ${checkpoint}" >&2; exit 1; }

cd "${repo_root}"
export TERM=xterm-256color HEADLESS=1
export PYTHONPATH="${repo_root}/source/agent_world:${repo_root}/source/agent_tasks:${repo_root}/source/agent_rl:${repo_root}"

echo "Checkpoint: ${checkpoint}"
echo "Resume at iteration 4001 with saved optimizer, 16384 environments, seed 42, headless."
echo "End at iteration 5999. track_ang_vel_z_square=${yaw_weight}; track_lin_vel_xy_square=${linear_weight}."
echo "Logs: logs/rsl_rl/holepassleg_v2_yaw_compare/*_${checkpoint_tag}_from4000"

# Match the historical checkpoint's contact lists in all runs. The added
# roller checks in the current flat task otherwise change its rewards/resets.
# RSL-RL restores Adam's state but initializes PPO's adaptive LR from config.
# Set it to the optimizer LR recorded in this specific checkpoint.
exec "${isaaclab_launcher}" -p scripts/rsl_rl/train.py \
  --task=Robotics-Dogleg-Holepass-v2 --num_envs=16384 --headless --device=cuda:0 \
  --checkpoint="${checkpoint}" --resume_training --seed=42 --max_iterations=1999 \
  --experiment_name=holepassleg_v2_yaw_compare \
  --run_name="${checkpoint_tag}_from4000" --checkpoint_tag="${checkpoint_tag}" \
  "env.chassis_roller_body_names=[]" \
  "agent.algorithm.learning_rate=0.00017085937500000009" \
  "env.rewards.track_ang_vel_z_square=${yaw_weight}" \
  "env.rewards.track_lin_vel_xy_square=${linear_weight}"
