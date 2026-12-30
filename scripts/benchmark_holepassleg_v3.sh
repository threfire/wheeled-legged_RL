#!/usr/bin/env bash
# 单卡顺序运行；每档都从同一个检查点、相同随机种子和全新优化器开始。
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"
export TERM=xterm-256color HEADLESS=1 HPV3_ASSET=full
export PYTHONPATH="$root/source/agent_world:$root/source/agent_tasks:$root/source/agent_rl:$root:$root/scripts"
lab=${ISAACLAB_SH:-/workspace/isaaclab/isaaclab.sh}
parent=${MJUMP_CHECKPOINT:-"$root/logs/rsl_rl/holepassleg_v2/2026-12-10_15-24-12_jupyter-wue549eu-pjkbk2dn/model_2500_mjump.pt"}
iterations=${BENCH_ITERS:-1000}
seed=${BENCH_SEED:-42}
stage=${BENCH_STAGE:-transfer}
export HPV3_FUSED=${HPV3_FUSED:-1}
export HPV3_PROFILE_AT=${HPV3_PROFILE_AT:-5}
read -r -a sizes <<< "${BENCH_ENVS:-8192 4096 2048}"
case "$stage" in
    transfer) task=MJump-Transfer ;;
    adaptive) task=Extension-Adaptive ;;
    *) echo 'BENCH_STAGE 仅支持 transfer 或 adaptive' >&2; exit 1 ;;
esac
[[ -x "$lab" ]] || { echo "找不到 Isaac Lab 启动器 $lab" >&2; exit 1; }
[[ -s "$parent" && "$parent" == *.pt ]] || { echo "请设置 MJUMP_CHECKPOINT 指向实际起始 .pt 文件" >&2; exit 1; }
[[ "$iterations" =~ ^[1-9][0-9]*$ && "${#sizes[@]}" -gt 0 ]] || exit 1
for size in "${sizes[@]}"; do
    [[ "$size" =~ ^[1-9][0-9]*$ ]] || { echo "无效环境数 $size" >&2; exit 1; }
done
experiment=holepassleg_v3_benchmark
id="$stage-$(date -u +%Y%m%dT%H%M%S)-$$"
out="$root/logs/rsl_rl/$experiment/$id"
mkdir -p "$out"
printf 'task=%s\nseed=%s\ncheckpoint=%s\nenvs=%s\niterations=%s\nfused=%s\nprofile_at=%s\n' \
    "$task" "$seed" "$parent" "${sizes[*]}" "$iterations" "$HPV3_FUSED" "$HPV3_PROFILE_AT" > "$out/run.txt"
echo "本轮对照结果存放在 $out"
failed=0
for size in "${sizes[@]}"; do
    echo "启动 $size 个环境，共 $iterations 轮"
    csv="$out/env_$size.csv"
    if HPV3_BENCH_CSV="$csv" "$lab" -p scripts/rsl_rl/train.py --headless --device="${DEVICE:-cuda:0}" \
        --task="Robotics-Dogleg-Holepass-$task-v3" --num_envs="$size" --seed="$seed" \
        --experiment_name="$experiment" --run_name="$id-$size" --checkpoint_tag=hpv3bench \
        --checkpoint="$parent" --max_iterations="$iterations" \
        && [[ -s "$csv" && $(wc -l < "$csv") -eq $((iterations+1)) ]]; then
        echo "完成 $size 档"
    else
        echo "$size 档失败或记录不完整，保留日志并继续下一档" >&2
        if [[ -f "$csv" ]]; then mv -- "$csv" "$out/partial_$size.csv"; fi
        failed=1
    fi
done
if compgen -G "$out/env_*.csv" > /dev/null; then
    # 汇总仅使用标准库，支持脱离 Isaac Lab 重新指定阈值。
    python3 scripts/rsl_rl/v3_benchmark.py "$out" "$@"
    echo "汇总表 $out/summary.csv"
fi
exit "$failed"
