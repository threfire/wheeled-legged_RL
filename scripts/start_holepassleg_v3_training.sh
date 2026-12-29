#!/usr/bin/env bash
# Ubuntu / Isaac Lab. 默认只训练基础平衡与运动，显式传入 all 才连续训练五阶段。
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"
export TERM=xterm-256color HEADLESS=1
export PYTHONPATH="$root/source/agent_world:$root/source/agent_tasks:$root/source/agent_rl:$root:$root/scripts"
lab=${ISAACLAB_SH:-/workspace/isaaclab/isaaclab.sh}
logs="$root/logs/rsl_rl/holepassleg_v3"
assets=source/agent_world/agent_world/assets/usd_files
usd="$assets/holepassleg_v3/holepassleg_v3.usdc"
stage=${1:-flat}
parent=${2:-}
chain="$(date -u +%Y%m%dT%H%M%S)-$$"
case "$stage" in
    all|build|flat) [[ -z "$parent" ]] || { echo "该入口不加载父模型" >&2; exit 2; } ;;
    yaw|hland|prog|mjump)
        [[ -s "$parent" ]] || { echo "请在第二个参数传入 V3 父模型路径" >&2; exit 2; } ;;
    *) echo "用法: bash $0 [build|all|flat|yaw|hland|prog|mjump] [父模型.pt]" >&2; exit 2 ;;
esac
if [[ "$stage" == build || ! -s "$usd" || scripts/holepassleg_v3_frame.py -nt "$usd" ||
      scripts/build_holepassleg_v2_usd.py -nt "$usd" || "$assets/holepassleg_v2/model.json" -nt "$usd" ||
      "$assets/holepassleg_v2/model_data.npz" -nt "$usd" ]]; then
    "$lab" -p scripts/build_holepassleg_v2_usd.py --v3
    [[ -s "$usd" ]] || { echo "V3 USD 生成失败" >&2; exit 1; }
fi
if [[ "$stage" == build ]]; then exit 0; fi

train_stage() {
    local key=$1 suffix=$2 tag=$3 last=$4 count=$5
    shift 5
    if [[ "$stage" != all && "$stage" != "$key" ]]; then return; fi
    local run="hpv3-$chain-$key"
    local args=()
    if [[ "$key" != flat ]]; then
        [[ "${parent##*/}" == "$expected" && -s "$parent" ]] ||
            { echo "阶段 $key 需要 $expected，收到 $parent" >&2; exit 1; }
        args+=("--checkpoint=$parent")
        if [[ "$key" == yaw ]]; then args+=(--resume_training --restore_adaptive_lr)
        else args+=(--resume_optimizer_only); fi
    fi
    echo "V3 $key  父模型 ${parent:-无}  目标 model_${last}_$tag.pt"
    "$lab" -p scripts/rsl_rl/train.py --headless --device="${DEVICE:-cuda:0}" \
        --task="Robotics-Dogleg-Holepass${suffix}-v3" --num_envs="${NUM_ENVS:-8192}" \
        --seed=42 --experiment_name=holepassleg_v3 --run_name="$run" \
        --checkpoint_tag="$tag" --max_iterations="$count" "${args[@]}" "$@"
    local files=("$logs"/*_"$run"/"model_${last}_$tag.pt")
    [[ ${#files[@]} == 1 && -s "${files[0]}" ]] ||
        { echo "未找到本次唯一的目标检查点，已停止接力 $run" >&2; exit 1; }
    parent=${files[0]}
    echo "已保存 $parent"
}

yaw_rewards=(env.rewards.track_ang_vel_z_square=-0.1 env.rewards.track_lin_vel_xy_square=-1.0)
# RSL-RL 从 0 开始编号。yaw 从 4001 继续，其余阶段从 0 开始。
train_stage flat "" hpv3 4000 4001
expected=model_4000_hpv3.pt
train_stage yaw "" yaw01 4500 500 "${yaw_rewards[@]}"
expected=model_4500_yaw01.pt
train_stage hland -HeightResponse hland 5999 6000 "${yaw_rewards[@]}"
expected=model_5999_hland.pt
train_stage prog -Progressive-Pretraining prog 4000 4001
expected=model_4000_prog.pt
train_stage mjump -Moving-Jump mjump 2500 2501
