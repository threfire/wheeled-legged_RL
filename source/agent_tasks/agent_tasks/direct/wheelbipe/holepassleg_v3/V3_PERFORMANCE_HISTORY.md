# V3 云端对照与 History 实验

## 云端运行

使用项目原有的 Isaac Lab 和 RSL-RL 3.x 训练环境。本次小规模联调使用 RSL-RL 3.1.2、PyTorch 2.7 和 Isaac Sim 内置的 Warp 1.8.2。若是从补丁同步，先在对应版本的干净仓库中执行 `git apply --check`，确认通过后执行 `git apply`。补丁不含权重和 Python 依赖。

在仓库根目录配置实际的训练机路径。脚本默认用整车、单卡、种子 42。

```bash
export ISAACLAB_SH=/workspace/isaaclab/isaaclab.sh
export MJUMP_CHECKPOINT=/path/to/model_2500_mjump.pt

# 先用相同的单帧策略比较采样规模，默认每档 1000 轮
bash scripts/benchmark_holepassleg_v3.sh

# 确定环境数后，单独启动需要的版本。以下沿用默认 8192。
NUM_ENVS=8192 bash scripts/start_holepassleg_v3_mjump_terrain_curriculum.sh
NUM_ENVS=8192 bash scripts/start_holepassleg_v3_history.sh
```

两条正式训练命令互相独立，都从指定检查点开始。单帧训练仍以 35 维观测运行。History 只支持自适应课程，实验目录为 `logs/rsl_rl/holepassleg_v3_history`，第一阶段 1000 轮的最终文件为 `model_999_hpv3history.pt`，第二阶段恢复该模型和优化器，继续 4000 轮，最终文件为 `model_3999_hpv3history.pt`。全程使用同一任务配置中的随机化和奖励。比较策略时固定任务、起点、环境数与种子，再复测平地跳跃、速度跟踪和各专项通过率。

## 并行环境数对照

对照脚本单卡顺序运行，每档从同一份权重重新创建优化器。默认只跑第一阶段整车 MJump 迁移。每个环境采集 24 步，每轮学习 5 个 epoch，每个 epoch 分 4 批，初始学习率 1e-4，目标 KL 0.01。三档每轮分别为 196608、98304、49152 个样本。脚本保留模型、TensorBoard 和运行配置，某一档失败后继续其他档，最终以非零状态退出。未完整的记录保留为 `partial_*.csv`，不参加汇总。

```bash
# 只在云端跑短程对照，或指定其他环境数和种子
BENCH_ITERS=100 BENCH_ENVS="8192 4096 2048" BENCH_SEED=42 bash scripts/benchmark_holepassleg_v3.sh

# 比较含滚动球的自适应地形时，三档共用已完成第一阶段的单帧权重
BENCH_STAGE=adaptive MJUMP_CHECKPOINT=/path/to/model_999_hpv3.pt bash scripts/benchmark_holepassleg_v3.sh
```

结果位于 `logs/rsl_rl/holepassleg_v3_benchmark/<阶段>-<时间>-<进程号>/`。先读 `run.txt` 和 `summary.csv`，再对照每档的 `env_*.csv`。每轮记录以下指标。

| 字段 | 含义 |
|---|---|
| collection_s、learn_s、fps | RSL-RL 记录的采样时间、学习时间与吞吐量。默认稳态中位数排除前 10 轮和分项计时轮 |
| rewards_ms、observations_ms、dones_ms、wheel_ms、legs_act_ms、spring_ms | 默认只在第 5 轮（从 0 计数）用 CUDA Event 分项计时，折合每个控制步。执行器包含该步内的全部物理子步，计时区间可能重叠。用 HPV3_PROFILE_AT=-1 关闭 |
| vx_rmse_mps、yaw_rmse_radps | 本步重采样指令前的前向速度和偏航角速度跟踪均方根误差，使用未裁剪误差 |
| attitude_rms_deg | 横滚、俯仰两角平方和的均方根，单位为度 |
| termination_rate、invalid_samples | 每个样本的非超时终止比例、数值异常或因数值保护被剔除的样本数 |
| elapsed_s、first_hit_s | 从开始学习到本轮日志前的墙钟秒数、首个同时达标窗口结束的墙钟秒数。包含先前轮次的日志和存盘开销，排除仿真启动 |

默认用成功完成的最大环境档最后 20 轮作为参照。比较各档连续 20 轮的三项均方根误差和终止率，四项均不高于参照且窗口没有异常样本才计为达标。参照窗口包含异常时不自动设目标，未达标或窗口不足时该格留空。这个指标用于筛选实验，起始策略已达标时需结合更难的独立评估和多种子结果判断。可在同一份 CSV 上重新指定窗口和四个上限，以下数值仅为命令示例。

```bash
python3 scripts/rsl_rl/v3_benchmark.py /path/to/results --window 20 --targets 0.5 0.8 10 0.005
```

## 动力学与奖励

V3 默认 `HPV3_FUSED=1`，将轮端 PI、电流量化、延迟和摩擦的 4 次 1 ms 递推合并到一个 Warp 核函数。髋关节 H 响应和线性气弹簧也分别运行融合核。轮端使用逐次噪声或自定义扰动时自动采用原来的 PyTorch 运算，保持采样顺序。执行器限幅、失能、随机化范围和复位语义保留。用 `HPV3_FUSED=0` 对照原动力学。单独核对两条路径可运行 `python scripts/benchmark_holepassleg_v3_fused.py --device cuda --iters 0`，参数改为正数可测局部耗时。该脚本使用模拟的父类接口，不包含 PhysX 和 PPO。

V2、V3 共用批量奖励聚合。保留缺项补零、课程权重变化、异常值逐项清零、物理异常整行清零以及按环境复位。跳跃和高度阶跃同时命中时保持跳跃优先。训练热路径已减少同步，复位和地形物体选择仍使用动态索引。

## V3-History 部署

策略每 20 ms 更新一次。训练和 ONNX 的输入顺序为当前帧、t−4、t−3、t−2、t−1，每帧 35 维。历史最远回看 80 ms。历史分支 140 → 64 → 16，与当前帧拼成 51 维，主网络 51 → 256 → 128 → 64 → 6。Critic 仍接收 78 维。首次从单帧迁移时扩展的 16 列权重置零，保留原动作输出，训练后才可能产生历史增益。

取回 History 检查点，在具备 PyTorch、ONNX、ONNX Runtime 的环境里执行导出。生成目录默认为 `checkpoints/holepassleg_v3/history`，包含 `policy.onnx`、`policy.c`、`policy.h` 和 `quantization_report.json`。请勿用单帧检查点代替已训练的 History 检查点。

```powershell
python scripts/export_holepassleg_v3_history.py --checkpoint D:/models/model_3999_hpv3history.pt
.\scripts\run_v3_history.bat
.\scripts\run_v3_history.bat --policy-backend onnx
python c/chassis/firmware.py policy-usb --history-dir checkpoints/holepassleg_v3/history
```

Windows MuJoCo 默认加载量化 C，另一条命令显式选择 ONNX。固件命令只在独立目录构建，不烧录。C 接口继续接收单帧 35 维，自行保存四帧历史，新增历史缓存 560 字节及初始化标记。首次推理用当前帧填满历史，进入新回合前调用 `policy_reset()`。ONNX 需要由调用方管理历史，Windows 入口已处理。
