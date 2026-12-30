#!/usr/bin/env bash
# Ubuntu / Isaac Lab. 默认只训练基础平衡与运动，显式传入 all 才连续训练五阶段。
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"
export TERM=xterm-256color HEADLESS=1
export PYTHONPATH="$root/source/agent_world:$root/source/agent_tasks:$root/source/agent_rl:$root:$root/scripts"
lab=${ISAACLAB_SH:-/workspace/isaaclab/isaaclab.sh}
experiment=holepassleg_v3
assets=source/agent_world/agent_world/assets/usd_files
export HPV3_ASSET=${HPV3_ASSET:-full}
stage=${1:-flat}
parent=${2:-}
chain="$(date -u +%Y%m%dT%H%M%S)-$$"
case "$stage" in
    full-compare|full-base|full-tuned)
        [[ $# == 1 ]] || { echo "整车对照从零训练，不接受起始检查点" >&2; exit 2; }
        export HPV3_ASSET=full
        NUM_ENVS=8192
        experiment=holepassleg_v3_full_scratch ;;
    all|build|flat)
        if [[ $# -ge 2 ]]; then
            [[ "$stage" == flat && "$HPV3_ASSET" == frame ]] ||
                { echo "仅裸骨架 flat 支持指定起始权重" >&2; exit 2; }
            expected=${parent##*/}
            [[ "$expected" =~ ^model_[0-9]+_hpv3\.pt$ && -f "$parent" && -s "$parent" ]] ||
                { echo "请传入有效的 V3 平地检查点路径，收到 $parent" >&2; exit 2; }
        fi ;;
    yaw|hland|prog|mjump)
        [[ -s "$parent" ]] || { echo "请在第二个参数传入 V3 父模型路径" >&2; exit 2; } ;;
    *) echo "用法: bash $0 [build|all|flat|yaw|hland|prog|mjump|full-compare|full-base|full-tuned] [父模型.pt]" >&2; exit 2 ;;
esac
logs="$root/logs/rsl_rl/$experiment"
if [[ "$stage" == build || "$HPV3_ASSET" == frame ]]; then
    usd="$assets/holepassleg_v3/holepassleg_v3.usdc"
    if [[ "$stage" == build || ! -s "$usd" || scripts/holepassleg_v3_frame.py -nt "$usd" ||
          scripts/build_holepassleg_v2_usd.py -nt "$usd" || "$assets/holepassleg_v2/model.json" -nt "$usd" ||
          "$assets/holepassleg_v2/model_data.npz" -nt "$usd" ]]; then
        "$lab" -p scripts/build_holepassleg_v2_usd.py --v3
        [[ -s "$usd" ]] || { echo "V3 USD 生成失败" >&2; exit 1; }
    fi
    if [[ "$stage" == build ]]; then exit 0; fi
elif [[ "$HPV3_ASSET" == full ]]; then
    usd="$assets/holepassleg_v2/holepassleg_v2.usdc"
    [[ -s "$usd" ]] || { echo "缺少整车资产 $usd" >&2; exit 1; }
    if [[ "$stage" == flat || "$stage" == all ]]; then
        expected=model_4000_hpv2.pt
        parent="$root/logs/rsl_rl/holepassleg_v2/2026-11-30_06-25_hpv2-250hz-16k-pre-rollerfix/$expected"
    fi
else
    echo "HPV3_ASSET 仅支持 full 或 frame" >&2; exit 2
fi
echo "V3 训练资产 $usd"

train_stage() {
    local key=$1 suffix=$2 tag=$3 last=$4 count=$5
    shift 5
    if [[ "$stage" != all && "$stage" != full-compare && "$stage" != "$key" ]]; then return; fi
    local run="hpv3-$HPV3_ASSET-$chain-$key"
    if [[ "$key" == full-* ]]; then run="hpv3-$key-8192-$chain"; fi
    local args=()
    if [[ -n "$parent" ]]; then
        [[ "${parent##*/}" == "$expected" && -s "$parent" ]] ||
            { echo "阶段 $key 需要有效的 $expected，收到 $parent" >&2; exit 1; }
        args+=("--checkpoint=$parent")
        case "$key" in
            yaw) args+=(--resume_training --restore_adaptive_lr) ;;
            hland|prog|mjump) args+=(--resume_optimizer_only) ;;
        esac
    fi
    echo "V3 $key  父模型 ${parent:-无}  目标 model_${last}_$tag.pt"
    "$lab" -p scripts/rsl_rl/train.py --headless --device="${DEVICE:-cuda:0}" \
        --task="Robotics-Dogleg-Holepass${suffix}-v3" --num_envs="${NUM_ENVS:-16384}" \
        --seed=42 --experiment_name="$experiment" --run_name="$run" \
        --checkpoint_tag="$tag" --max_iterations="$count" "${args[@]}" "$@"
    local files=("$logs"/*_"$run"/"model_${last}_$tag.pt")
    [[ ${#files[@]} == 1 && -s "${files[0]}" ]] ||
        { echo "未找到本次唯一的目标检查点，已停止接力 $run" >&2; exit 1; }
    parent=${files[0]}
    echo "已保存 $parent"
}

if [[ "$stage" == full-* ]]; then
    # 隔离 A 组写回的 parent，串行执行时 B 组也从零开始。
    (train_stage full-base "" hpv3 4000 4001)
    train_stage full-tuned "" hpv3 4000 4001 \
        env.rewards.track_ang_vel_z_square=-0.1 \
        env.rewards.track_lin_vel_xy=1.25 \
        env.rewards.stand_still_lin_vel=-1.25
    exit 0
fi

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
