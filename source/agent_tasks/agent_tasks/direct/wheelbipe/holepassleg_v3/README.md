# Holepass-leg V3 裸骨架训练

在 Ubuntu 原有 Isaac Lab 环境的仓库根目录执行。默认使用
`/workspace/isaaclab/isaaclab.sh`、`cuda:0`、8192 个环境和 seed 42。

```bash
bash scripts/start_holepassleg_v3_training.sh
```

首次启动自动构建独立的 `usd_files/holepassleg_v3/holepassleg_v3.usdc`。
默认只训练第一阶段 `flat`，从第 0 轮到第 4000 轮，保存 `model_4000_hpv3.pt` 后停止。
只生成资产用 `build`，显式传入 `all` 才连续训练五阶段。日志位于
`logs/rsl_rl/holepassleg_v3/`，每次运行使用独立标识。首阶段随机初始化。
后续阶段可单独运行，第二个参数传入下表中对应的 V3 父模型完整路径。

| 阶段 | 父模型 | 目标文件 | 课程 |
|---|---|---|---|
| flat | 无 | model_4000_hpv3.pt | 平衡、调高、速度跟踪 |
| yaw | model_4000_hpv3.pt | model_4500_yaw01.pt | 角速度平方误差权重 −0.1，线速度 −1 |
| hland | model_4500_yaw01.pt | model_5999_hland.pt | 高度阶跃、空中落地、高姿态收腿 |
| prog | model_5999_hland.pt | model_4000_prog.pt | 第 2200 轮引入原地跳，分三级提高目标 |
| mjump | model_4000_prog.pt | model_2500_mjump.pt | 20% 原地跳，第 1000 轮增加 10% 运动跳 |

各阶段保留网络、优化器和自适应学习率。yaw 从 4001 继续，其余新课程从 0 开始。
V2 渐进阶段的首次启动记录缺失，V3 明确选用 hland 最后一轮。
prog 连续训练，2000 轮保留存档，无需人为中断。运动跳跃关闭台阶课程。

## 资产与同步

保留 CAD 双腿、轮、气弹簧和髋电机。机架为四块简化板，质心估计在
基座原点下方 28 mm，惯量按 310 × 320 × 136 mm 均质包络估算。
双腿含轮约 4.211 kg，基座含髋约 6.539 kg。启动时只随机化机架质量，
整机 10.5～11 kg。继续使用 V2 的质心扰动和执行器随机化。

同步到 Ubuntu 时需带上当前工作区中已校准的 V2 任务与资产，以及
`source/agent_world/agent_world/assets/` 下的 `hip_identified_params.json`、
`holepass_hip.py`、`holepass_wheel.py`、`holepass_wheel_params.py`。
共用 `usd_files/holepassleg_v2/model.json` 和 `model_data.npz` 的腿部 CAD、网格和 IK。
无需 Windows 仿真目录。保留髋 H 响应模型和左右轮独立 PI，气弹簧标称
450～650 N、500 N·s/m、40 N，无主动前馈。
