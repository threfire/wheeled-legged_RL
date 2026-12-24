# Holepass v2 经典 MuJoCo 3v3 部署

本目录包含独立 ROS 2 / MuJoCo 工作区、Holepass v2 模型、3v3 STL 地图和键盘控制。
默认策略为 `holepassleg-v2-2500-mjump.onnx`，来源为最新运动跳跃训练的
`model_2500_mjump.pt`。完整模型来源、校验值和历史模型见 [模型管理清单](MODEL_CATALOG.md)。

首次使用时，在本目录构建：

```bash
./scripts/build.sh
```

仿真终端：

```bash
cd /root/gpufree-data/wheeled-legged_RL/mujoco_3v3_deployment
./scripts/start_holepassleg_v2_sim.sh
```

键盘终端：

```bash
cd /root/gpufree-data/wheeled-legged_RL/mujoco_3v3_deployment
./scripts/start_holepassleg_v2_classic_map_keyboard.sh
```

仿真默认使用经典 MuJoCo 界面、自由视角、3v3 STL 地图，机器人出生于地图中央。
两端默认 ROS domain 为 `77`；如需隔离，在两个终端中设置相同的
`WHEELBIPE_CLASSIC_MAP_DOMAIN_ID`。

旧的各检查点仿真启动脚本已移除，只保留 `start_holepassleg_v2_sim.sh` 作为默认入口。
`demo.sh` 是共用底层入口；键盘、构建和资产准备脚本继续保留。
如果终端设置过 `WHEELBIPE_RL_MODEL_PATH`，它会优先于默认模型；恢复默认：

```bash
unset WHEELBIPE_RL_MODEL_PATH
./scripts/start_holepassleg_v2_sim.sh
```
