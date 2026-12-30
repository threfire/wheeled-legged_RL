"""V3 云端对照。训练时只在每轮记录日志时取回一组统计量，汇总仅需标准库。"""

import argparse
import csv
import math
import os
from pathlib import Path
import statistics
import time


QUALITY = ("vx_rmse_mps", "yaw_rmse_radps", "attitude_rms_deg", "termination_rate")
PROFILE = ("rewards", "observations", "dones", "wheel", "legs_act", "spring")


class RolloutMetrics:
    def __init__(self, env, steps):
        import torch

        self.steps = steps
        self.count = 0
        self.totals = torch.zeros(6, device=env.device)
        self.events = {}
        self.profiling = False

    def observe(self, vx, yaw, roll, pitch, terminated, unsafe):
        import torch

        # 异常样本不参与 RMSE 分母，单独计数并禁止含异常的窗口达标。
        errors = torch.stack((vx, yaw, roll, pitch), dim=0)
        valid = ~unsafe & torch.isfinite(errors).all(dim=0)
        sq = errors.masked_fill(~valid[None, :], 0.).square().sum(dim=1)
        self.totals[:4].add_(sq)
        self.totals[4:].add_(torch.stack((terminated.sum(), (~valid).sum())))
        self.count += 1

    def profile(self, owner, method, name):
        import torch

        original = getattr(owner, method)
        pairs = self.events[name] = []

        def timed(*args, **kwargs):
            if not self.profiling:
                return original(*args, **kwargs)
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            result = original(*args, **kwargs)
            end.record()
            pairs.append((start, end))
            return result

        setattr(owner, method, timed)

    def finish(self, n):
        if self.count != self.steps:
            raise RuntimeError(f"期望每轮 {self.steps} 个控制步，实际 {self.count}")
        vx, yaw, roll, pitch, term, invalid = self.totals.tolist()
        self.totals.zero_()
        self.count = 0
        valid = n - invalid
        measured = [math.sqrt(x / valid) if valid else math.inf for x in (vx, yaw, roll + pitch)]
        measured[2] = math.degrees(measured[2])
        result = dict(zip(QUALITY, [*measured, term / n]))
        result["invalid_samples"] = int(invalid)
        for name, pairs in self.events.items():
            if pairs:
                result[name + "_ms"] = sum(s.elapsed_time(e) for s, e in pairs) / self.steps
                pairs.clear()
        return result


def install_benchmark(runner, env, output, log_dir):
    if not hasattr(runner, "log") or getattr(runner, "gpu_world_size", 1) != 1:
        raise ValueError("V3 对照需要单 GPU RSL-RL 3.x OnPolicyRunner")
    n = env.num_envs * runner.num_steps_per_env
    metrics = env._v3_benchmark = RolloutMetrics(env, runner.num_steps_per_env)
    profile_at = int(os.getenv("HPV3_PROFILE_AT", "-1"))
    if profile_at >= 0:
        if not str(env.device).startswith("cuda"):
            raise ValueError("分项计时需要 CUDA")
        for name in PROFILE[:3]:
            metrics.profile(env, "_get_" + name, name)
        for name in PROFILE[3:5]:
            metrics.profile(env.robot.actuators[name], "compute", name)
        metrics.profile(env, "_apply_spring", "spring")
        metrics.profiling = profile_at == 0

    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["iteration", "envs", "samples", "elapsed_s", "collection_s", "learn_s", "fps",
              *QUALITY, "invalid_samples", *(name + "_ms" for name in PROFILE), "log_dir"]
    with path.open("x", newline="", encoding="utf-8") as stream:
        csv.writer(stream).writerow(fields)
    original = runner.log
    start = time.perf_counter()

    def log(locs, *args, **kwargs):
        record = metrics.finish(n)
        elapsed = time.perf_counter() - start
        collect, learn = locs["collection_time"], locs["learn_time"]
        it = locs["it"]
        record.update(iteration=it, envs=env.num_envs, samples=n, elapsed_s=elapsed,
                      collection_s=collect, learn_s=learn, fps=n / (collect + learn), log_dir=log_dir)
        with path.open("a", newline="", encoding="utf-8") as stream:
            csv.DictWriter(stream, fieldnames=fields).writerow(record)
        metrics.profiling = it + 1 == profile_at
        return original(locs, *args, **kwargs)

    runner.log = log


def read_run(path):
    with path.open(encoding="utf-8") as stream:
        return [{k: float(v) for k, v in row.items() if k != "log_dir" and v}
                for row in csv.DictReader(stream)]


def window_quality(rows):
    # 各轮样本数相同。异常窗口仅作展示，不用于达标判定。
    return [math.sqrt(statistics.mean(row[key] ** 2 for row in rows)) for key in QUALITY[:3]] + [
        statistics.mean(row[QUALITY[-1]] for row in rows)
    ]


def summarize(folder, warmup, window, targets=None):
    runs = [read_run(p) for p in folder.glob("env_*.csv")]
    runs = sorted((r for r in runs if r), key=lambda r: r[0]["envs"], reverse=True)
    if not runs or warmup < 0 or window < 1:
        raise ValueError("缺少对照数据或窗口参数无效")
    if targets is None:
        reference = runs[0]
        if len(reference) >= window and not any(r["invalid_samples"] for r in reference[-window:]):
            targets = window_quality(reference[-window:])
    if targets is not None and (len(targets) != len(QUALITY) or not all(math.isfinite(t) and t >= 0 for t in targets)):
        raise ValueError("目标依次为非负的前向速度、偏航角速度、姿态和终止率阈值")
    out = []
    for run in runs:
        steady = [r for r in run[warmup:] if "rewards_ms" not in r]
        end = window_quality(run[-window:])
        reached = None
        if targets is not None:
            for i in range(window, len(run) + 1):
                chunk = run[i-window:i]
                if not any(r["invalid_samples"] for r in chunk) and all(
                    v <= t for v, t in zip(window_quality(chunk), targets)
                ):
                    reached = run[i-1]
                    break
        row = {"envs": int(run[0]["envs"]), "iterations": len(run), "samples_per_iteration": int(run[0]["samples"]),
               "elapsed_s": run[-1]["elapsed_s"], "steady_rounds": len(steady)}
        for key in ("collection_s", "learn_s", "fps"):
            row["median_" + key] = statistics.median(r[key] for r in steady) if steady else ""
        row.update(zip(QUALITY, end))
        row["invalid_samples"] = int(sum(r["invalid_samples"] for r in run))
        row["first_hit_s"] = reached["elapsed_s"] if reached else ""
        row["window"] = window
        row.update(("target_" + key, target) for key, target in zip(QUALITY, targets or [""] * len(QUALITY)))
        out.append(row)
        print(f"{row['envs']:>5} 环境，{len(run)} 轮，采样中位数 {row['median_collection_s']} s，"
              f"PPO 中位数 {row['median_learn_s']} s，首次达标时间 {row['first_hit_s'] or '未达标或窗口不足'}")
    with (folder / "summary.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=out[0])
        writer.writeheader()
        writer.writerows(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--window", type=int, default=20)
    parser.add_argument("--targets", type=float, nargs=4)
    args = parser.parse_args()
    summarize(args.folder, args.warmup, args.window, args.targets)
