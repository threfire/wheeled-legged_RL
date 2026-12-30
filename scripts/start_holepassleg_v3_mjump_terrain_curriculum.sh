#!/usr/bin/env bash
# V3 full-vehicle continuation from the V2 2500 MJump checkpoint.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"
export TERM=xterm-256color HEADLESS=1 HPV3_ASSET=full
export PYTHONPATH="$root/source/agent_world:$root/source/agent_tasks:$root/source/agent_rl:$root:$root/scripts"
lab=${ISAACLAB_SH:-/workspace/isaaclab/isaaclab.sh}
experiment=holepassleg_v3_mjump_terrain
num_envs=${NUM_ENVS:-8192}
parent="$root/logs/rsl_rl/holepassleg_v2/2026-12-10_15-24-12_jupyter-wue549eu-pjkbk2dn/model_2500_mjump.pt"
chain="$(date -u +%Y%m%dT%H%M%S)-$$"

[[ -s "$parent" ]] || { echo "缺少起始检查点 $parent" >&2; exit 1; }

train_stage() {
    local task=$1 key=$2 restore_optimizer=$3
    local run="hpv3-mjump-$key-$chain"
    local args=(--checkpoint="$parent")
    if [[ "$restore_optimizer" == yes ]]; then
        args+=(--resume_optimizer_only)
    fi
    echo "V3 阶段 $key，起点 $parent，并行环境 $num_envs"
    "$lab" -p scripts/rsl_rl/train.py --headless --device="${DEVICE:-cuda:0}" \
        --task="Robotics-Dogleg-Holepass${task}-v3" --num_envs="$num_envs" \
        --seed=42 --experiment_name="$experiment" --run_name="$run" \
        --checkpoint_tag=hpv3 --max_iterations=1000 "${args[@]}"
    local files=("$root/logs/rsl_rl/$experiment"/*_"$run"/model_999_hpv3.pt)
    [[ ${#files[@]} == 1 && -s "${files[0]}" ]] || {
        echo "阶段 $key 未保存唯一的 model_999_hpv3.pt，停止后续训练" >&2
        exit 1
    }
    parent=${files[0]}
    echo "阶段 $key 检查点 $parent"
}

train_stage -MJump-Transfer 00-mjump-weight-transfer no
train_stage -Extension-Turn 01-high-speed-turn yes
train_stage -Extension-Pellets 02-17mm-pellets yes
train_stage -Extension-SplitLevel 03-split-level-balance yes
train_stage -Extension-Stairs 04-stairs yes
