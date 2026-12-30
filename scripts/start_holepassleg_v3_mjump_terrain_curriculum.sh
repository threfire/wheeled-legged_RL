#!/usr/bin/env bash
# V3 full-vehicle continuation from the V2 2500 MJump checkpoint.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"
export TERM=xterm-256color HEADLESS=1 HPV3_ASSET=full
export PYTHONPATH="$root/source/agent_world:$root/source/agent_tasks:$root/source/agent_rl:$root:$root/scripts"
lab=${ISAACLAB_SH:-/workspace/isaaclab/isaaclab.sh}
experiment=holepassleg_v3_mjump_terrain
tag=hpv3
variant=
num_envs=${NUM_ENVS:-8192}
mode=${COURSE_MODE:-adaptive}
[[ "$mode" == adaptive || "$mode" == staged ]] || { echo "COURSE_MODE 仅支持 adaptive 或 staged" >&2; exit 1; }
if [[ ${HPV3_HISTORY:-0} == 1 ]]; then
    [[ "$mode" == adaptive ]] || { echo "V3-History 只支持 1000 + 4000 轮自适应课程" >&2; exit 1; }
    experiment=holepassleg_v3_history
    tag=hpv3history
    variant=-History
fi
parent=${MJUMP_CHECKPOINT:-"$root/logs/rsl_rl/holepassleg_v2/2026-12-10_15-24-12_jupyter-wue549eu-pjkbk2dn/model_2500_mjump.pt"}
chain="$(date -u +%Y%m%dT%H%M%S)-$$"

[[ -f "$parent" && -s "$parent" && "$parent" == *.pt ]] || {
    echo "起始检查点不可用 $parent，请用 MJUMP_CHECKPOINT 指定 V2 MJump 的 .pt 文件" >&2
    exit 1
}

train_stage() {
    local task=$1 key=$2 restore_optimizer=$3 iterations=${4:-1000}
    local final="model_$((iterations - 1))_${tag}.pt"
    local run="$tag-mjump-$key-$chain"
    local args=(--checkpoint="$parent")
    if [[ "$restore_optimizer" == yes ]]; then
        args+=(--resume_optimizer_only)
    fi
    echo "V3 阶段 $key，起点 $parent，并行环境 $num_envs"
    "$lab" -p scripts/rsl_rl/train.py --headless --device="${DEVICE:-cuda:0}" \
        --task="Robotics-Dogleg-Holepass${variant}${task}-v3" --num_envs="$num_envs" \
        --seed=42 --experiment_name="$experiment" --run_name="$run" \
        --checkpoint_tag="$tag" --max_iterations="$iterations" "${args[@]}"
    local files=("$root/logs/rsl_rl/$experiment"/*_"$run"/"$final")
    [[ ${#files[@]} == 1 && -s "${files[0]}" ]] || {
        echo "阶段 $key 未保存唯一的 $final，停止后续训练" >&2
        exit 1
    }
    parent=${files[0]}
    echo "阶段 $key 检查点 $parent"
}

train_stage -MJump-Transfer 00-mjump-weight-transfer no
if [[ "$mode" == adaptive ]]; then
    train_stage -Extension-Adaptive 01-adaptive yes 4000
else
    train_stage -Extension-Turn 01-high-speed-turn yes
    train_stage -Extension-Pellets 02-17mm-pellets yes
    train_stage -Extension-SplitLevel 03-split-level-balance yes
    train_stage -Extension-Stairs 04-stairs yes
fi
